"""NumPy のみで第1段階最適化を行う緩和曲線計算（実験用）。

既存の trans.py から型定義・バリデーション・第2段階オフセット計算を再利用し、
第1段階の非線形最小二乗ソルバーのみ scipy を使わず Levenberg-Marquardt 法で解く。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from .bezier import CubicBezier
from .trans import (
    _EPS,
    _NEG_KAPPA_TOL,
    TransitionCurveSet,
    TransitionEvaluation,
    TransitionOptions,
    TransitionResult,
    _validate_options,
    _validate_radius_angle,
    offset_transition_curve,
)


def _solve_least_squares_lm(
    residuals_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    max_iter: int = 100,
    ftol: float = 1e-12,
    xtol: float = 1e-10,
    gtol: float = 1e-10,
) -> tuple[np.ndarray, float, bool, str]:
    """Box 制約付き非線形最小二乗問題を NumPy のみの Levenberg-Marquardt 法で解く。"""
    z = np.clip(np.asarray(x0, dtype=np.float64), lb, ub)
    n = z.size
    r = residuals_fn(z)
    cost = 0.5 * float(np.dot(r, r))

    eps_jac = math.sqrt(float(np.finfo(np.float64).eps))
    lam = 1e-3

    for _ in range(max_iter):
        # 前進（境界付近では後退）差分ヤコビアン
        jac = np.empty((r.size, n), dtype=np.float64)
        for j in range(n):
            h = eps_jac * max(abs(float(z[j])), 1.0)
            if z[j] + h > ub[j]:
                h = -h
            z_pert = z.copy()
            z_pert[j] += h
            r_pert = residuals_fn(z_pert)
            jac[:, j] = (r_pert - r) / h

        grad = jac.T @ r
        if float(np.max(np.abs(grad))) < gtol:
            return z, cost, True, "gtol satisfied"

        jtj = jac.T @ jac
        diag_scale = np.maximum(np.diag(jtj), 1.0)

        accepted = False
        for _ in range(20):
            lhs = jtj + lam * np.diag(diag_scale)
            try:
                step = -np.linalg.solve(lhs, grad)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue

            z_cand = np.clip(z + step, lb, ub)
            actual_step = z_cand - z
            if float(np.linalg.norm(actual_step)) <= xtol * (1.0 + float(np.linalg.norm(z))):
                r_cand = residuals_fn(z_cand)
                cost_cand = 0.5 * float(np.dot(r_cand, r_cand))
                if cost_cand <= cost:
                    return z_cand, cost_cand, True, "xtol satisfied"
                return z, cost, True, "xtol satisfied"

            r_cand = residuals_fn(z_cand)
            cost_cand = 0.5 * float(np.dot(r_cand, r_cand))

            if cost_cand < cost:
                d_cost = cost - cost_cand
                z = z_cand
                r = r_cand
                cost = cost_cand
                lam = max(lam / 3.0, 1e-12)
                accepted = True
                if d_cost <= ftol * max(cost, 1.0):
                    return z, cost, True, "ftol satisfied"
                break

            lam *= 10.0
            if lam > 1e12:
                return z, cost, True, "damping limit reached"

        if not accepted:
            break

    return z, cost, False, "max_iter exceeded"


def transition_curve(
    radius: float,
    angle: float,
    *,
    options: TransitionOptions | None = None,
) -> TransitionResult:
    """第1段階（NumPy LM ソルバー版）：kappa(0)=0, kappa(1)=1/R を満たす基準緩和曲線を求める。"""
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

    z_opt, opt_cost, success, msg = _solve_least_squares_lm(residuals, x0=x0, lb=lb, ub=ub)
    if not success:
        raise RuntimeError(f"緩和曲線の最適化が収束しませんでした: {msg}")

    l1_opt, l2_opt = float(z_opt[0]), float(z_opt[1])
    curve = build_curve(z_opt)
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
        optimizer_cost=opt_cost,
        warnings=tuple(warns),
    )
    return TransitionResult(
        radius=r,
        angle=ang_deg,
        curve=curve,
        evaluation=evaluation,
        options=opts,
    )


def transition_curve_set(
    radius: float,
    angle: float,
    offsets: Sequence[float] = (),
    *,
    options: TransitionOptions | None = None,
    n_ref_dense: int = 4000,
) -> TransitionCurveSet:
    """第1段階（NumPy LM 版）＋第2段階を一気通貫で計算する。"""
    base = transition_curve(radius, angle, options=options)
    offset_results = tuple(
        offset_transition_curve(base, d, n_eval=base.options.n_eval, n_ref_dense=n_ref_dense)
        for d in offsets
    )
    return TransitionCurveSet(base=base, offsets=offset_results)
