"""緩和曲線（単線・複線平行オフセット）の計算。

spec_30trans.md（第1段階）および spec_31trans_parallel.md（第2段階）に基づく。
座標系は spec_00general.md のスクリーン左手系（+x 右, +y 下, 時計回り angle > 0）。
長さの単位は mm、角度入力は deg、曲率の単位は 1/mm。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._optimize import least_squares_lm
from .bezier import CubicBezier


_EPS = 1e-12
_SPACING_WARN_MM = 0.5
_MIN_SPEED_WARN = 1e-3
_NEG_KAPPA_TOL = -1e-9


def _cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _make_exit_curve(curve: CubicBezier) -> CubicBezier:
    """入口緩和曲線（P0..P3）から出口緩和曲線（P4..P7）を生成する。

    左右反転（x 軸方向反転）＋パラメータ反転＋始点 P4=(0, 0) への平行移動を行い、
    右カーブのまま曲率・カントが t=0 -> t=1 で減少する制御点を返す。
    """
    p0, p1, p2, p3 = curve.points
    return CubicBezier(
        np.array(
            [
                [0.0, 0.0],
                [p3[0] - p2[0], p2[1] - p3[1]],
                [p3[0] - p1[0], p1[1] - p3[1]],
                [p3[0] - p0[0], p0[1] - p3[1]],
            ],
            dtype=np.float64,
        )
    )


def _validate_radius_angle(radius: float, angle: float) -> tuple[float, float]:
    r = float(radius)
    ang = float(angle)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError(f"radius は正の有限値である必要があります: {radius}")
    if not math.isfinite(ang) or not (0.0 < ang < 90.0):
        raise ValueError(f"angle は 0 < angle < 90 の範囲で指定してください: {angle}")
    return r, ang


def _validate_options(options: TransitionOptions) -> None:
    if options.n_samples < 2:
        raise ValueError(f"n_samples は 2 以上である必要があります: {options.n_samples}")
    if options.n_eval < 2:
        raise ValueError(f"n_eval は 2 以上である必要があります: {options.n_eval}")
    if options.w_end < 0.0 or not math.isfinite(options.w_end):
        raise ValueError(f"w_end は非負の有限値である必要があります: {options.w_end}")
    if options.alpha_deriv < 0.0 or not math.isfinite(options.alpha_deriv):
        raise ValueError(f"alpha_deriv は非負の有限値である必要があります: {options.alpha_deriv}")
    if options.gamma_length < 0.0 or not math.isfinite(options.gamma_length):
        raise ValueError(f"gamma_length は非負の有限値である必要があります: {options.gamma_length}")


@dataclass(frozen=True)
class TransitionOptions:
    """第1段階最適化のパラメータ（spec_30trans.md 4.4節の既定値）。"""

    n_samples: int = 50
    w_end: float = 10.0
    alpha_deriv: float = 0.05
    gamma_length: float = 0.01
    n_eval: int = 400


@dataclass(frozen=True)
class TransitionEvaluation:
    """単線緩和曲線の評価指標。"""

    arc_length: float
    kappa_start: float
    kappa_end: float
    kappa_min: float
    radius_end: float
    max_abs_cd: float
    optimizer_cost: float
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """JSON シリアライズ可能な辞書表現を返す。

        Returns:
            単線緩和曲線の評価指標を含む辞書。
        """
        return {
            "arc_length": self.arc_length,
            "kappa_start": self.kappa_start,
            "kappa_end": self.kappa_end,
            "kappa_min": self.kappa_min,
            "radius_end": self.radius_end,
            "max_abs_cd": self.max_abs_cd,
            "optimizer_cost": self.optimizer_cost,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ParallelEvaluation:
    """複線オフセット緩和曲線の評価指標。"""

    arc_length: float
    max_spacing_error: float
    rms_spacing_error: float
    max_abs_delta_t: float
    kappa_start: float
    kappa_end: float
    kappa_min: float
    radius_end: float
    max_abs_cd: float
    min_speed: float
    min_offset_factor: float
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """JSON シリアライズ可能な辞書表現を返す。

        Returns:
            複線オフセット緩和曲線の評価指標を含む辞書。
        """
        return {
            "arc_length": self.arc_length,
            "max_spacing_error": self.max_spacing_error,
            "rms_spacing_error": self.rms_spacing_error,
            "max_abs_delta_t": self.max_abs_delta_t,
            "kappa_start": self.kappa_start,
            "kappa_end": self.kappa_end,
            "kappa_min": self.kappa_min,
            "radius_end": self.radius_end,
            "max_abs_cd": self.max_abs_cd,
            "min_speed": self.min_speed,
            "min_offset_factor": self.min_offset_factor,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class TransitionResult:
    """第1段階（基準緩和曲線）の計算結果。"""

    radius: float
    angle: float  # 交角 [deg]
    curve: CubicBezier
    evaluation: TransitionEvaluation
    options: TransitionOptions

    @property
    def exit_curve(self) -> CubicBezier:
        """出口側（t=0 で曲率 1/R・カント最大、t=1 で曲率 0・カント 0）の制御点 P4..P7。

        Returns:
            始点 P4=(0, 0) 基準の出口側 CubicBezier。
        """
        return _make_exit_curve(self.curve)

    def to_dict(self) -> dict[str, object]:
        """JSON シリアライズ可能な辞書表現を返す。

        Returns:
            radius・angle・curve・exit_curve・evaluation・options を含む辞書。
        """
        return {
            "radius": self.radius,
            "angle": self.angle,
            "curve": self.curve.to_dict(),
            "exit_curve": self.exit_curve.to_dict(),
            "evaluation": self.evaluation.to_dict(),
            "options": {
                "n_samples": self.options.n_samples,
                "w_end": self.options.w_end,
                "alpha_deriv": self.options.alpha_deriv,
                "gamma_length": self.options.gamma_length,
                "n_eval": self.options.n_eval,
            },
        }


@dataclass(frozen=True)
class ParallelTransitionResult:
    """第2段階（オフセット緩和曲線）の計算結果。"""

    base_radius: float
    angle: float  # 交角 [deg]
    offset: float  # D [mm]（>0 外線, <0 内線）
    target_radius: float  # R + D [mm]
    curve: CubicBezier  # 絶対座標（p0 = q0）
    evaluation: ParallelEvaluation

    @property
    def origin(self) -> np.ndarray:
        """基準点 q0（絶対座標）。

        Returns:
            形状 (2,) の読み取り専用座標配列 [mm]。
        """
        return self.curve.origin

    @property
    def relative_points(self) -> np.ndarray:
        """q0 基準の相対制御点 shape (4, 2)。VRMNX 入力用。

        Returns:
            形状 (4, 2) の読み取り専用座標配列 [mm]。
        """
        return self.curve.relative_points

    @property
    def exit_curve(self) -> CubicBezier:
        """出口側（t=0 で曲率 1/(R+D)・カント最大、t=1 で曲率 0・カント 0）の相対制御点 P4..P7。

        Returns:
            始点 P4=(0, 0) 基準の出口側 CubicBezier。
        """
        return _make_exit_curve(self.curve)

    def to_dict(self) -> dict[str, object]:
        """JSON シリアライズ可能な辞書表現を返す。

        Returns:
            オフセット緩和曲線の各種座標・評価指標を含む辞書。
        """
        return {
            "base_radius": self.base_radius,
            "angle": self.angle,
            "offset": self.offset,
            "target_radius": self.target_radius,
            "origin": self.origin.tolist(),
            "curve": self.curve.to_dict(),
            "exit_curve": self.exit_curve.to_dict(),
            "evaluation": self.evaluation.to_dict(),
        }


@dataclass(frozen=True)
class TransitionCurveSet:
    """第1段階＋第2段階を一気通貫で計算した結果セット。"""

    base: TransitionResult
    offsets: tuple[ParallelTransitionResult, ...]

    def get_offset(self, offset: float) -> ParallelTransitionResult:
        """指定したオフセット距離の結果を取得する。

        Args:
            offset: 取得対象のオフセット距離 D [mm]。

        Returns:
            一致する ParallelTransitionResult。

        Raises:
            KeyError: 指定したオフセット距離の結果が見つからない場合。
        """
        target = float(offset)
        for item in self.offsets:
            if math.isclose(item.offset, target, rel_tol=0.0, abs_tol=1e-9):
                return item
        raise KeyError(f"指定されたオフセット距離の結果が見つかりません: {offset}")

    def to_dict(self) -> dict[str, object]:
        """JSON シリアライズ可能な辞書表現を返す。

        Returns:
            "base" および "offsets" をキーに持つ辞書。
        """
        return {
            "base": self.base.to_dict(),
            "offsets": [item.to_dict() for item in self.offsets],
        }


def transition_curve(
    radius: float,
    angle: float,
    *,
    options: TransitionOptions | None = None,
) -> TransitionResult:
    """第1段階：kappa(0)=0, kappa(1)=1/R を厳密に満たす基準緩和曲線を求める。

    Args:
        radius: 終端接続先の円曲線半径 R [mm]（> 0）
        angle: 交角 [deg]（0 < angle < 90）
        options: 最適化・評価オプション（省略時は既定値）

    Returns:
        第1段階の計算結果（TransitionResult）。

    Raises:
        ValueError: 入力値またはオプションが不正な場合
        RuntimeError: 最適化が収束しない、または算出されたハンドル配置が無効な場合
    """
    r, ang_deg = _validate_radius_angle(radius, angle)
    opts = options if options is not None else TransitionOptions()
    _validate_options(opts)

    theta = float(np.deg2rad(ang_deg))
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    dir_end = np.array([cos_t, sin_t], dtype=np.float64)

    p0 = np.array([0.0, 0.0], dtype=np.float64)
    t_grid = np.linspace(0.0, 1.0, opts.n_samples + 1)
    dt = 1.0 / opts.n_samples

    weights = np.ones_like(t_grid)
    weights[0] = opts.w_end

    s_ref = max(r * theta, 1.0)
    x0 = np.array([s_ref / 3.0, s_ref / 3.0], dtype=np.float64)
    lb = np.array([1e-2 * s_ref, 1e-2 * s_ref], dtype=np.float64)
    ub = np.array([3.0 * s_ref, 3.0 * s_ref], dtype=np.float64)

    def build_curve(z: np.ndarray) -> CubicBezier:
        l1 = float(z[0])
        l2 = float(z[1])
        # kappa(0) = 0 厳密条件: P2_y = 0 => Y = L2 * sin(theta)
        # kappa(1) = 1/R 厳密条件: X = L1 + L2*cos(theta) + 3*L2^2 / (2*R*sin(theta))
        y = l2 * sin_t
        x = l1 + l2 * cos_t + (3.0 * l2**2) / (2.0 * r * sin_t)
        p1 = np.array([l1, 0.0], dtype=np.float64)
        p3 = np.array([x, y], dtype=np.float64)
        p2 = p3 - l2 * dir_end
        return CubicBezier.from_points(p0, p1, p2, p3)

    def residuals(z: np.ndarray) -> np.ndarray:
        bez = build_curve(z)
        kappa = np.asarray(bez.curvature(t_grid), dtype=np.float64)
        cd_norm = r * kappa - t_grid
        r_cd = np.sqrt(weights) * cd_norm
        r_deriv = np.sqrt(opts.alpha_deriv) * np.array([
            (cd_norm[1] - cd_norm[0]) / dt,
            (cd_norm[-1] - cd_norm[-2]) / dt,
        ])
        chord = float(np.linalg.norm(bez.p3 - bez.p0))
        r_len = np.array([math.sqrt(opts.gamma_length) * ((chord - s_ref) / s_ref)])
        return np.concatenate([r_cd, r_deriv, r_len])

    res = least_squares_lm(residuals, x0=x0, bounds=(lb, ub))
    if not res.success:
        raise RuntimeError(f"緩和曲線の最適化が収束しませんでした: {res.message}")

    l1_opt, l2_opt = float(res.x[0]), float(res.x[1])
    curve = build_curve(res.x)
    if l1_opt <= 0.0 or l2_opt <= 0.0 or l1_opt >= float(curve.p2[0] - curve.p0[0]):
        raise RuntimeError("算出された制御点のハンドル配置が無効です（逆転・縮退）。")

    t_eval = np.linspace(0.0, 1.0, opts.n_eval + 1)
    kappa_eval = np.asarray(curve.curvature(t_eval), dtype=np.float64)
    k0 = float(kappa_eval[0])
    k1 = float(kappa_eval[-1])
    k_min = float(np.min(kappa_eval))
    r_end = (1.0 / k1) if abs(k1) > _EPS else float("inf")
    max_abs_cd = float(np.max(np.abs(r * kappa_eval - t_eval)))
    arc_len = float(curve.arc_lengths(t_eval)[-1])

    warns: list[str] = []
    if k_min < _NEG_KAPPA_TOL:
        warns.append(f"負曲率を検出しました (kappa_min={k_min:.6e} 1/mm)")

    evaluation = TransitionEvaluation(
        arc_length=arc_len,
        kappa_start=k0,
        kappa_end=k1,
        kappa_min=k_min,
        radius_end=r_end,
        max_abs_cd=max_abs_cd,
        optimizer_cost=float(res.cost),
        warnings=tuple(warns),
    )
    return TransitionResult(
        radius=r,
        angle=ang_deg,
        curve=curve,
        evaluation=evaluation,
        options=opts,
    )


def offset_transition_curve(
    base: TransitionResult,
    offset: float,
    *,
    n_eval: int = 400,
    n_ref_dense: int = 4000,
) -> ParallelTransitionResult:
    """第2段階：基準緩和曲線から距離 offset [mm] だけオフセットした緩和曲線を閉形式で求める。

    オフセット距離 D = offset の符号規約:
      - D > 0: 外線（進行方向左側、目標半径 R + D）
      - D < 0: 内線（進行方向右側、目標半径 R + D）

    Args:
        base: 第1段階の基準緩和曲線結果
        offset: オフセット距離 D [mm]
        n_eval: 評価時の分割数
        n_ref_dense: 最短距離評価時の基準曲線分割数

    Returns:
        第2段階の計算結果（ParallelTransitionResult）。

    Raises:
        ValueError: offset や分割数が不正、または base.radius + offset <= 0 の場合
        RuntimeError: オフセット折り返し (1 + D*kappa_P <= 0) やハンドル逆転が生じた場合
    """
    d = float(offset)
    if not math.isfinite(d):
        raise ValueError(f"offset は有限値である必要があります: {offset}")
    if n_eval < 2:
        raise ValueError(f"n_eval は 2 以上である必要があります: {n_eval}")
    if n_ref_dense < 10:
        raise ValueError(f"n_ref_dense は 10 以上である必要があります: {n_ref_dense}")

    r_target = base.radius + d
    if r_target <= 0.0:
        raise ValueError(
            f"目標半径 base.radius + offset が非正です (R={base.radius}, D={d})"
        )

    p_curve = base.curve
    t_eval = np.linspace(0.0, 1.0, n_eval + 1)
    kappa_p = np.asarray(p_curve.curvature(t_eval), dtype=np.float64)
    min_offset_factor = float(np.min(1.0 + d * kappa_p))
    if min_offset_factor <= 0.0:
        raise RuntimeError(
            f"オフセット曲線が折り返す条件 (1 + D*kappa_P <= 0) を検出しました "
            f"(min={min_offset_factor:.6g}, D={d})"
        )

    # 端点の位置・接線・外側単位法線
    t_end = np.array([0.0, 1.0], dtype=np.float64)
    p_end = p_curve.pos(t_end)
    u_end = p_curve.unit_tangent(t_end)
    n_end = p_curve.unit_normal(t_end)

    q0 = p_end[0] + d * n_end[0]
    q3 = p_end[1] + d * n_end[1]
    u0 = u_end[0]
    u1 = u_end[1]

    sin_theta = _cross2d(u0, u1)
    if abs(sin_theta) < _EPS:
        raise RuntimeError("交角が 0 または 180 度に近いため閉形式解を求められません。")

    # kappa_Q(0) = 0  <=>  u0 x (q3 - l2*u1 - q0) = 0
    l2 = _cross2d(u0, q3 - q0) / sin_theta
    # kappa_Q(1) = 1/(R+D)  <=>  (2/(3*l2^2)) * (u1 x (q0 + l1*u0 - q3)) = 1/(R+D)
    l1 = (_cross2d(u1, q0 - q3) - (1.5 * l2**2) / r_target) / sin_theta

    q1 = q0 + l1 * u0
    q2 = q3 - l2 * u1
    span_02 = float(np.dot(q2 - q0, u0))
    if l1 <= 0.0 or l2 <= 0.0 or l1 >= span_02:
        raise RuntimeError(
            f"算出されたオフセット曲線のハンドル配置が無効です "
            f"(l1={l1:.4f}, l2={l2:.4f}, span_02={span_02:.4f})"
        )

    q_curve = CubicBezier.from_points(q0, q1, q2, q3)

    # 評価指標
    q_pts = q_curve.pos(t_eval)
    speed_q = np.asarray(q_curve.speed(t_eval), dtype=np.float64)
    kappa_q = np.asarray(q_curve.curvature(t_eval), dtype=np.float64)
    arc_len = float(q_curve.arc_lengths(t_eval)[-1])

    # 真の複線間隔誤差（Q 上の各点から P 曲線への最短距離 - |D|）
    t_dense = np.linspace(0.0, 1.0, n_ref_dense + 1)
    p_dense = p_curve.pos(t_dense)
    min_dist = np.empty(len(q_pts), dtype=np.float64)
    nearest_t = np.empty(len(q_pts), dtype=np.float64)
    chunk = 100
    for i in range(0, len(q_pts), chunk):
        diff = q_pts[i : i + chunk, None, :] - p_dense[None, :, :]
        dist2 = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
        idx = np.argmin(dist2, axis=1)
        min_dist[i : i + chunk] = np.sqrt(dist2[np.arange(len(idx)), idx])
        nearest_t[i : i + chunk] = t_dense[idx]

    err_geom = min_dist - abs(d)
    e_max_geom = float(np.max(np.abs(err_geom)))
    e_rms_geom = float(np.sqrt(np.mean(err_geom**2)))
    max_abs_dt = float(np.max(np.abs(t_eval - nearest_t)))

    k0 = float(kappa_q[0])
    k1 = float(kappa_q[-1])
    k_min = float(np.min(kappa_q))
    r_end = (1.0 / k1) if abs(k1) > _EPS else float("inf")
    max_abs_cd = float(np.max(np.abs(r_target * kappa_q - t_eval)))
    min_speed = float(np.min(speed_q))

    warns: list[str] = []
    if k_min < _NEG_KAPPA_TOL:
        warns.append(f"負曲率を検出しました (kappa_min={k_min:.6e} 1/mm)")
    if min_speed < _MIN_SPEED_WARN:
        warns.append(f"速度が極端に小さい箇所があります (min_speed={min_speed:.6e})")
    if e_max_geom > _SPACING_WARN_MM:
        warns.append(f"最大複線間隔誤差が {_SPACING_WARN_MM} mm を超えています ({e_max_geom:.4f} mm)")

    evaluation = ParallelEvaluation(
        arc_length=arc_len,
        max_spacing_error=e_max_geom,
        rms_spacing_error=e_rms_geom,
        max_abs_delta_t=max_abs_dt,
        kappa_start=k0,
        kappa_end=k1,
        kappa_min=k_min,
        radius_end=r_end,
        max_abs_cd=max_abs_cd,
        min_speed=min_speed,
        min_offset_factor=min_offset_factor,
        warnings=tuple(warns),
    )
    return ParallelTransitionResult(
        base_radius=base.radius,
        angle=base.angle,
        offset=d,
        target_radius=r_target,
        curve=q_curve,
        evaluation=evaluation,
    )


def transition_curve_set(
    radius: float,
    angle: float,
    offsets: Sequence[float] = (),
    *,
    options: TransitionOptions | None = None,
    n_ref_dense: int = 4000,
) -> TransitionCurveSet:
    """第1段階（基準曲線）と第2段階（複数オフセット）を一気通貫で計算する。

    Args:
        radius: 基準円曲線半径 R [mm]（> 0）
        angle: 交角 [deg]（0 < angle < 90）
        offsets: オフセット距離 D [mm] のシーケンス（>0 外線, <0 内線）
        options: 第1段階の最適化・評価オプション（省略時は既定値）
        n_ref_dense: 第2段階最短距離評価時の基準曲線分割数

    Returns:
        第1段階と全オフセット曲線をまとめた TransitionCurveSet。

    Raises:
        ValueError: 入力値・オプション・オフセット値が不正な場合
        RuntimeError: 最適化未収束、折り返し、またはハンドル配置異常が発生した場合
    """
    base = transition_curve(radius, angle, options=options)
    offset_results = tuple(
        offset_transition_curve(
            base,
            d,
            n_eval=base.options.n_eval,
            n_ref_dense=n_ref_dense,
        )
        for d in offsets
    )
    return TransitionCurveSet(base=base, offsets=offset_results)
