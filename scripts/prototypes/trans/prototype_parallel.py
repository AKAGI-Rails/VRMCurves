"""複線区間の緩和曲線（第1段階＋第2段階）一気通貫プロトタイプ検証スクリプト

spec_00general.md / spec_30trans.md / spec_31trans_parallel.md に基づき、
基準半径 R [mm]、交角 theta [deg]、オフセット距離リスト D [mm] から
基準曲線 P(t) と各オフセット曲線 Q(t) を一気通貫で計算・検証する。

座標系（スクリーン左手系）:
  - +x: 画面右方向
  - +y: 画面下方向
  - theta > 0: 時計回り（右カーブ、kappa >= 0）
  - 法線ベクトル n(t) = (t_y(t), -t_x(t))（進行方向左向き = 外側向き）
  - D > 0: 外線（目標半径 R + D）
  - D < 0: 内線（目標半径 R + D）

曲率制約方針:
  - 始端部の負曲率を完全に回避するため、第1段階・第2段階ともに kappa(0) = 0 をハード制約化。
  - 終端曲率 kappa(1) = 1/R（第1段階）、kappa_Q(1) = 1/(R+D)（第2段階）をハード制約化。
    （kappa(1) >= 1/(R+D) の境界を満たしつつ、真の複線間隔誤差とカント均衡度を最良化する。）
  - この結果、第1段階は2変数 (L1, L2) の非線形最小二乗、第2段階は閉形式（最適化不要）で解ける。
"""

from __future__ import annotations

import argparse
import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt


EPS = 1e-12


def cubic_bezier_derivatives(
    P0: np.ndarray,
    P1: np.ndarray,
    P2: np.ndarray,
    P3: np.ndarray,
    t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """3次ベジエ曲線の位置・1階微分・速さ・符号付き曲率を評価する。"""
    t = np.asarray(t, dtype=float)
    u = 1.0 - t

    P = (
        (u**3)[:, None] * P0
        + (3.0 * (u**2) * t)[:, None] * P1
        + (3.0 * u * (t**2))[:, None] * P2
        + (t**3)[:, None] * P3
    )
    dP = (
        (3.0 * (u**2))[:, None] * (P1 - P0)
        + (6.0 * u * t)[:, None] * (P2 - P1)
        + (3.0 * (t**2))[:, None] * (P3 - P2)
    )
    ddP = (
        (6.0 * u)[:, None] * (P2 - 2.0 * P1 + P0)
        + (6.0 * t)[:, None] * (P3 - 2.0 * P2 + P1)
    )

    speed = np.hypot(dP[:, 0], dP[:, 1])
    cross = dP[:, 0] * ddP[:, 1] - dP[:, 1] * ddP[:, 0]
    kappa = cross / np.maximum(speed**3, EPS)
    return P, dP, speed, kappa


def outward_unit_normal(dP: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """スクリーン左手系における進行方向左向き（右カーブ外側向き）単位法線 n=(ty, -tx)。"""
    unit_t = dP / np.maximum(speed, EPS)[:, None]
    return np.column_stack([unit_t[:, 1], -unit_t[:, 0]])


def compute_arc_length(speed: np.ndarray, t: np.ndarray) -> np.ndarray:
    """台形則による累積弧長 s(t)。"""
    s = np.zeros_like(t, dtype=float)
    dt = np.diff(t)
    s[1:] = np.cumsum(0.5 * (speed[:-1] + speed[1:]) * dt)
    return s


def cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


# ---------------------------------------------------------------------------
# 第1段階: 基準緩和曲線 P(t) (2変数: kappa(0)=0, kappa(1)=1/R ハード制約)
# ---------------------------------------------------------------------------

def solve_stage1_transition(
    R: float,
    theta_deg: float,
    n_samples: int = 50,
    w_end: float = 10.0,
    alpha_deriv: float = 0.05,
    gamma_length: float = 0.01,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], object]:
    """R [mm] と theta_deg [deg] から kappa(0)=0, kappa(1)=1/R を満たす基準曲線 P0..P3 を求める。"""
    if R <= 0.0:
        raise ValueError("R は正の値である必要があります。")
    if not (0.0 < theta_deg < 90.0):
        raise ValueError("theta_deg は 0 < theta_deg < 90 の範囲で指定してください。")

    theta = np.deg2rad(theta_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    dir_end = np.array([cos_t, sin_t], dtype=float)

    P0 = np.array([0.0, 0.0], dtype=float)
    t_grid = np.linspace(0.0, 1.0, n_samples + 1)
    dt = 1.0 / n_samples

    weights = np.ones_like(t_grid)
    weights[0] = w_end

    s_ref = max(R * theta, 1.0)
    x0 = np.array([s_ref / 3.0, s_ref / 3.0], dtype=float)
    lb = np.array([1e-2 * s_ref, 1e-2 * s_ref], dtype=float)
    ub = np.array([3.0 * s_ref, 3.0 * s_ref], dtype=float)

    def build_points(z: np.ndarray):
        L1, L2 = z
        # kappa(0) = 0 厳密条件: P2_y = 0 => Y = L2 * sin(theta)
        # kappa(1) = 1/R 厳密条件: X = L1 + L2*cos(theta) + 3*L2^2 / (2*R*sin(theta))
        Y = L2 * sin_t
        X = L1 + L2 * cos_t + (3.0 * L2**2) / (2.0 * R * sin_t)
        P1 = np.array([L1, 0.0], dtype=float)
        P3 = np.array([X, Y], dtype=float)
        P2 = P3 - L2 * dir_end
        return P0, P1, P2, P3

    def residuals(z: np.ndarray) -> np.ndarray:
        pts = build_points(z)
        _, _, _, kappa = cubic_bezier_derivatives(*pts, t_grid)
        cd_norm = R * kappa - t_grid
        r_cd = np.sqrt(weights) * cd_norm
        r_deriv = np.sqrt(alpha_deriv) * np.array([
            (cd_norm[1] - cd_norm[0]) / dt,
            (cd_norm[-1] - cd_norm[-2]) / dt,
        ])
        chord = np.linalg.norm(pts[3] - pts[0])
        r_len = np.array([np.sqrt(gamma_length) * ((chord - s_ref) / s_ref)])
        return np.concatenate([r_cd, r_deriv, r_len])

    res = least_squares(residuals, x0=x0, bounds=(lb, ub), method="trf")
    return build_points(res.x), res


# ---------------------------------------------------------------------------
# 第2段階: 平行オフセット緩和曲線 Q(t) (閉形式: kappa_Q(0)=0, kappa_Q(1)=1/(R+D))
# ---------------------------------------------------------------------------

def solve_stage2_closed_form(
    P_pts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    R: float,
    D: float,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], dict]:
    """端点オフセット一致 + 接線固定 + kappa_Q(0)=0 + kappa_Q(1)=1/(R+D) の閉形式解。"""
    R_target = R + D
    if R_target <= 0.0:
        raise ValueError(f"目標半径 R + D が非正です (R={R}, D={D})。")

    P0, P1, P2, P3 = P_pts
    t_end = np.array([0.0, 1.0], dtype=float)
    P_end, dP_end, sp_end, _ = cubic_bezier_derivatives(P0, P1, P2, P3, t_end)
    n_end = outward_unit_normal(dP_end, sp_end)

    q0 = P_end[0] + D * n_end[0]
    q3 = P_end[1] + D * n_end[1]
    u0 = dP_end[0] / max(sp_end[0], EPS)
    u1 = dP_end[1] / max(sp_end[1], EPS)

    sin_theta = cross2d(u0, u1)
    if abs(sin_theta) < EPS:
        raise ValueError("交角が 0 または 180 度に近いため閉形式解を求められません。")

    # kappa_Q(0) = 0  <=>  u0 x (q3 - l2*u1 - q0) = 0
    l2 = cross2d(u0, q3 - q0) / sin_theta
    # kappa_Q(1) = 1/(R+D)  <=>  (2/(3*l2^2)) * (u1 x (q0 + l1*u0 - q3)) = 1/(R+D)
    l1 = (cross2d(u1, q0 - q3) - (1.5 * l2**2) / R_target) / sin_theta

    q1 = q0 + l1 * u0
    q2 = q3 - l2 * u1

    span_02 = float(np.dot(q2 - q0, u0))
    valid_handles = (l1 > 0.0) and (l2 > 0.0) and (l1 < span_02)

    info = {
        "l1": float(l1),
        "l2": float(l2),
        "span_02": span_02,
        "valid_handles": valid_handles,
    }
    return (q0, q1, q2, q3), info


# ---------------------------------------------------------------------------
# 評価指標計算
# ---------------------------------------------------------------------------

def evaluate_curve_pair(
    P_pts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    Q_pts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    R: float,
    D: float,
    n_eval: int = 400,
    n_ref_dense: int = 4000,
) -> dict:
    """真の複線間隔誤差・同一断面カント差・曲率・カント均衡・異常検知を計算する。"""
    t = np.linspace(0.0, 1.0, n_eval + 1)
    P, dP, speed_P, kappa_P = cubic_bezier_derivatives(*P_pts, t)
    n_P = outward_unit_normal(dP, speed_P)
    T = P + D * n_P

    Q, _, speed_Q, kappa_Q = cubic_bezier_derivatives(*Q_pts, t)
    s_Q = compute_arc_length(speed_Q, t)

    # 1. 真の複線間隔誤差（Q 上の各点から P 曲線への最短距離 - |D|）と同一断面パラメータ差
    t_dense = np.linspace(0.0, 1.0, n_ref_dense + 1)
    P_dense, _, _, _ = cubic_bezier_derivatives(*P_pts, t_dense)
    min_dist = np.empty(len(Q), dtype=float)
    nearest_t = np.empty(len(Q), dtype=float)
    chunk = 100
    for i in range(0, len(Q), chunk):
        diff = Q[i : i + chunk, None, :] - P_dense[None, :, :]
        dist2 = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
        idx = np.argmin(dist2, axis=1)
        min_dist[i : i + chunk] = np.sqrt(dist2[np.arange(len(idx)), idx])
        nearest_t[i : i + chunk] = t_dense[idx]
    err_geom = min_dist - abs(D)
    delta_t = t - nearest_t

    # 2. 曲率と終端等価半径
    R_target = R + D
    kappa_target = 1.0 / R_target
    k0 = float(kappa_Q[0])
    k1 = float(kappa_Q[-1])
    k_min = float(np.min(kappa_Q))
    R_end = (1.0 / k1) if abs(k1) > EPS else float("inf")

    # 3. 無次元カント不足量 Cd~(t) = (R+D)*kappa_Q(t) - t
    cd_norm = R_target * kappa_Q - t

    # 4. 異常チェック
    cusp_pre = bool(np.min(1.0 + D * kappa_P) <= 0.0)
    kappa_reversal = bool(k_min < -1e-9)
    min_speed = float(np.min(speed_Q))

    return {
        "t": t,
        "s_Q": s_Q,
        "P": P,
        "T": T,
        "Q": Q,
        "kappa_P": kappa_P,
        "kappa_Q": kappa_Q,
        "cd_norm": cd_norm,
        "err_geom": err_geom,
        "e_max_geom": float(np.max(np.abs(err_geom))),
        "e_rms_geom": float(np.sqrt(np.mean(err_geom**2))),
        "max_abs_dt": float(np.max(np.abs(delta_t))),
        "R_target": R_target,
        "R_end": R_end,
        "R_end_err": R_end - R_target,
        "kappa_start": k0,
        "kappa_min": k_min,
        "kappa_end": k1,
        "kappa_end_err": k1 - kappa_target,
        "cd_abs_max": float(np.max(np.abs(cd_norm))),
        "min_speed": min_speed,
        "cusp_pre": cusp_pre,
        "kappa_reversal": kappa_reversal,
    }


def format_relative_points(Q_pts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> str:
    q0, q1, q2, q3 = Q_pts
    dq1 = q1 - q0
    dq2 = q2 - q0
    dq3 = q3 - q0
    return (
        f"  q0 (abs): ({q0[0]:8.4f}, {q0[1]:8.4f}) mm\n"
        f"  dq1(rel): ({dq1[0]:8.4f}, {dq1[1]:8.4f}) mm\n"
        f"  dq2(rel): ({dq2[0]:8.4f}, {dq2[1]:8.4f}) mm\n"
        f"  dq3(rel): ({dq3[0]:8.4f}, {dq3[1]:8.4f}) mm"
    )


def plot_results(
    R: float,
    theta_deg: float,
    P_pts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    results_by_d: list[tuple[float, dict]],
    save_path: str | None = None,
) -> plt.Figure:
    """実形状（スクリーン左手系）・複線間隔誤差・曲率・Cd~ を可視化する。"""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    ax_xy, ax_err, ax_kappa, ax_cd = axes.ravel()

    t_plot = np.linspace(0.0, 1.0, 401)
    P_plot, _, _, kappa_P = cubic_bezier_derivatives(*P_pts, t_plot)
    ax_xy.plot(P_plot[:, 0], P_plot[:, 1], "k-", linewidth=2.0, label=f"Base P (R={R:g})")
    ax_kappa.plot(t_plot, kappa_P * 1000.0, "k--", linewidth=1.4, label=f"Base P (R={R:g})")
    ax_cd.plot(t_plot, R * kappa_P - t_plot, "k--", linewidth=1.4, label=f"Base P (R={R:g})")

    cmap = plt.get_cmap("tab10")
    for idx, (D, ev) in enumerate(results_by_d):
        color = cmap(idx % 10)
        tag = f"D={D:+g} (R={R + D:g})"

        ax_xy.plot(ev["T"][:, 0], ev["T"][:, 1], linestyle=":", color=color, alpha=0.6, linewidth=1.2)
        ax_xy.plot(ev["Q"][:, 0], ev["Q"][:, 1], linestyle="-", color=color, linewidth=1.6, label=tag)
        ax_err.plot(ev["t"], ev["err_geom"], linestyle="-", color=color, linewidth=1.6, label=tag)
        ax_kappa.plot(ev["t"], ev["kappa_Q"] * 1000.0, linestyle="-", color=color, linewidth=1.6, label=tag)
        ax_cd.plot(ev["t"], ev["cd_norm"], linestyle="-", color=color, linewidth=1.6, label=tag)

    ax_xy.set_title(f"Track Geometry (Screen LHS: +y down)  R={R:g} mm, theta={theta_deg:g} deg")
    ax_xy.set_xlabel("x [mm]")
    ax_xy.set_ylabel("y [mm]")
    ax_xy.invert_yaxis()
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(fontsize=8, loc="best")

    ax_err.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_err.set_title("True Track Spacing Error (dist(Q(t), P) - |D|)")
    ax_err.set_xlabel("t")
    ax_err.set_ylabel("error [mm]")
    ax_err.grid(True, alpha=0.3)
    ax_err.legend(fontsize=8, loc="best")

    ax_kappa.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_kappa.set_title("Curvature kappa(t)  [kappa(0)=0, kappa(1)=1/(R+D)]")
    ax_kappa.set_xlabel("t")
    ax_kappa.set_ylabel("kappa [1/m]")
    ax_kappa.grid(True, alpha=0.3)
    ax_kappa.legend(fontsize=8, loc="best")

    ax_cd.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_cd.set_title("Dimensionless Cant Deficiency Cd~(t) = (R+D)*kappa_Q(t) - t")
    ax_cd.set_xlabel("t")
    ax_cd.set_ylabel("Cd~ [-]")
    ax_cd.grid(True, alpha=0.3)
    ax_cd.legend(fontsize=8, loc="best")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="複線緩和曲線（始端曲率0・閉形式第2段階）プロトタイプ")
    parser.add_argument("--R", type=float, default=835.0, help="基準半径 [mm] (default: 835)")
    parser.add_argument("--theta", type=float, default=15.0, help="交角 [deg] (default: 15)")
    parser.add_argument(
        "--offsets",
        type=float,
        nargs="+",
        default=[-34.0, 34.0, 68.0],
        help="オフセット距離 D [mm] のリスト (default: -34 34 68)",
    )
    parser.add_argument("--no-plot", action="store_true", help="matplotlib ウィンドウを表示しない")
    parser.add_argument("--save-fig", type=str, default=None, help="グラフ保存先パス")
    args = parser.parse_args()

    print(f"=== Stage 1: Base Transition Curve (R={args.R:g} mm, theta={args.theta:g} deg) ===")
    print("  Constraints: kappa(0) = 0, kappa(1) = 1/R")
    P_pts, res1 = solve_stage1_transition(R=args.R, theta_deg=args.theta)
    t_eval = np.linspace(0.0, 1.0, 401)
    _, _, _, kP = cubic_bezier_derivatives(*P_pts, t_eval)
    print(
        f"  success={res1.success}, cost={res1.cost:.6e}, "
        f"k(0)={kP[0]*1000:+.5f}/m, k_min={kP.min()*1000:+.5f}/m, "
        f"R_end={1.0/kP[-1]:.3f} mm, max|Cd~|={np.max(np.abs(args.R*kP - t_eval)):.5f}"
    )
    for i, pt in enumerate(P_pts):
        print(f"  P{i}: ({pt[0]:8.4f}, {pt[1]:8.4f}) mm")

    print(f"\n=== Stage 2: Parallel Offset Curves (closed-form, D={args.offsets}) ===")
    print("  Constraints: q0=T0, q3=TM, tangent fixed, kappa_Q(0)=0, kappa_Q(1)=1/(R+D)")

    results_by_d: list[tuple[float, dict]] = []
    for D in args.offsets:
        print(f"\n--- D = {D:+g} mm  (target R = {args.R + D:g} mm) ---")
        Q_pts, info = solve_stage2_closed_form(P_pts, R=args.R, D=D)
        ev = evaluate_curve_pair(P_pts, Q_pts, R=args.R, D=D)

        warns = []
        if not info["valid_handles"]:
            warns.append("[WARN:invalid_handles]")
        if ev["cusp_pre"]:
            warns.append("[WARN:offset_cusp]")
        if ev["kappa_reversal"]:
            warns.append("[WARN:kappa<0]")
        if ev["min_speed"] < 1e-3:
            warns.append("[WARN:low_speed]")
        warn_str = (" " + " ".join(warns)) if warns else ""

        print(
            f"  l1={info['l1']:.4f}, l2={info['l2']:.4f} | "
            f"e_geom(max/rms)={ev['e_max_geom']:.4f}/{ev['e_rms_geom']:.4f} mm | "
            f"max|dt|={ev['max_abs_dt']:.4f} ({ev['max_abs_dt']*4:.3f} deg @4deg) | "
            f"R_end={ev['R_end']:.3f} mm (err={ev['R_end_err']:+.3f}) | "
            f"k(0)={ev['kappa_start']*1000:+.5f}/m, k_min={ev['kappa_min']*1000:+.5f}/m | "
            f"max|Cd~|={ev['cd_abs_max']:.4f}{warn_str}"
        )
        print(format_relative_points(Q_pts))
        results_by_d.append((D, ev))

    if not args.no_plot or args.save_fig:
        fig = plot_results(args.R, args.theta, P_pts, results_by_d, save_path=args.save_fig)
        if not args.no_plot:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    main()
