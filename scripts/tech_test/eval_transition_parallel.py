"""複線緩和曲線（第1段階＋第2段階）の工学的評価・可視化スクリプト。

vrmcurves.transition_curve_set() の計算結果を用いて、実形状（スクリーン左手系）・
真の複線間隔誤差・曲率 kappa(t)・無次元カント不足量 Cd~(t) を確認する。

実行例:
    venv\\Scripts\\python.exe scripts\\tech_test\\eval_transition_parallel.py --radius 835 --angle 15 --offsets -34 34 68
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from vrmcurves import CubicBezier, TransitionCurveSet, transition_curve_set


def _spacing_error_profile(
    base_curve: CubicBezier,
    offset_curve: CubicBezier,
    offset: float,
    t_eval: np.ndarray,
    n_ref_dense: int = 4000,
) -> np.ndarray:
    """Q(t) 上の各点から基準曲線 P への最短距離 - |D| を返す。"""
    q_pts = offset_curve.pos(t_eval)
    t_dense = np.linspace(0.0, 1.0, n_ref_dense + 1)
    p_dense = base_curve.pos(t_dense)

    min_dist = np.empty(len(q_pts), dtype=np.float64)
    chunk = 100
    for i in range(0, len(q_pts), chunk):
        diff = q_pts[i : i + chunk, None, :] - p_dense[None, :, :]
        dist2 = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
        min_dist[i : i + chunk] = np.sqrt(np.min(dist2, axis=1))
    return min_dist - abs(offset)


def format_relative_points(curve: CubicBezier) -> str:
    rel = curve.relative_points
    return (
        f"  dq0(rel): ({rel[0, 0]:8.4f}, {rel[0, 1]:8.4f}) mm\n"
        f"  dq1(rel): ({rel[1, 0]:8.4f}, {rel[1, 1]:8.4f}) mm\n"
        f"  dq2(rel): ({rel[2, 0]:8.4f}, {rel[2, 1]:8.4f}) mm\n"
        f"  dq3(rel): ({rel[3, 0]:8.4f}, {rel[3, 1]:8.4f}) mm"
    )


def plot_parallel_evaluation(
    curve_set: TransitionCurveSet,
    n_samples: int = 400,
    n_ref_dense: int = 4000,
    save_path: str | None = None,
) -> plt.Figure:
    """基準曲線＋各オフセット曲線の評価グラフ（2x2）を描画する。"""
    base = curve_set.base
    r_base = base.radius
    angle = base.angle
    p_curve = base.curve

    t = np.linspace(0.0, 1.0, n_samples + 1)
    p_pts = p_curve.pos(t)
    p_normal = p_curve.unit_normal(t)
    length_p = p_curve.arc_lengths(t)
    kappa_p = np.asarray(p_curve.curvature(t), dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    ax_xy, ax_kappa, ax_err, ax_cd = axes.ravel()

    ax_xy.plot(p_pts[:, 0], p_pts[:, 1], "k-", linewidth=2.0, label=f"Base P (R={r_base:g})")
    ax_kappa.plot(length_p, kappa_p, "k--", linewidth=1.4, label=f"Base P (R={r_base:g})")
    ax_cd.plot(length_p, r_base * kappa_p - t, "k--", linewidth=1.4, label=f"Base P (R={r_base:g})")

    cmap = plt.get_cmap("tab10")
    for idx, item in enumerate(curve_set.offsets):
        color = cmap(idx % 10)
        d = item.offset
        r_target = item.target_radius
        tag = f"D={d:+g} (R={r_target:g})"

        target_pts = p_pts + d * p_normal
        q_pts = item.curve.pos(t)
        length_q = item.curve.arc_lengths(t)
        kappa_q = np.asarray(item.curve.curvature(t), dtype=np.float64)
        err_geom = _spacing_error_profile(p_curve, item.curve, d, t, n_ref_dense=n_ref_dense)
        cd_norm = r_target * kappa_q - t

        ax_xy.plot(target_pts[:, 0], target_pts[:, 1], linestyle=":", color=color, alpha=0.6, linewidth=1.2)
        ax_xy.plot(q_pts[:, 0], q_pts[:, 1], linestyle="-", color=color, linewidth=1.6, label=tag)
        ax_err.plot(t, err_geom, linestyle="-", color=color, linewidth=1.6, label=tag)
        ax_kappa.plot(length_q, kappa_q, linestyle="-", color=color, linewidth=1.6, label=tag)
        ax_cd.plot(length_q, cd_norm, linestyle="-", color=color, linewidth=1.6, label=tag)

    ax_xy.set_title(f"Track Geometry (Screen LHS: +y down)  R={r_base:g} mm, angle={angle:g} deg")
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
    ax_kappa.set_title("Curvature kappa(l)  [kappa(0)=0, kappa(1)=1/(R+D)]")
    ax_kappa.set_xlabel("l [mm]")
    ax_kappa.set_ylabel("kappa [1/mm]")
    ax_kappa.grid(True, alpha=0.3)
    ax_kappa.legend(fontsize=8, loc="best")

    ax_cd.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_cd.set_title("Dimensionless Cant Deficiency Cd~(l) = (R+D)*kappa_Q(l) - t")
    ax_cd.set_xlabel("l [mm]")
    ax_cd.set_ylabel("Cd~ [-]")
    ax_cd.grid(True, alpha=0.3)
    ax_cd.legend(fontsize=8, loc="best")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="複線緩和曲線の工学的評価・可視化")
    parser.add_argument("--radius", "-R", type=float, default=835.0, help="基準半径 R [mm] (default: 835)")
    parser.add_argument("--angle", "-a", type=float, default=15.0, help="交角 [deg] (default: 15)")
    parser.add_argument(
        "--offsets",
        "-D",
        type=float,
        nargs="+",
        default=[-34.0, 34.0, 68.0],
        help="オフセット距離 D [mm] のリスト (default: -34 34 68)",
    )
    parser.add_argument("--samples", type=int, default=400, help="評価プロットの分割数 (default: 400)")
    parser.add_argument("--no-plot", action="store_true", help="matplotlib ウィンドウを表示しない")
    parser.add_argument("--save-fig", type=str, default=None, help="グラフ保存先パス")
    args = parser.parse_args()

    curve_set = transition_curve_set(
        radius=args.radius,
        angle=args.angle,
        offsets=args.offsets,
    )
    base = curve_set.base
    bev = base.evaluation

    print(f"=== Stage 1: Base Transition Curve (R={base.radius:g} mm, angle={base.angle:g} deg) ===")
    print(
        f"  arc_length={bev.arc_length:.4f} mm | cost={bev.optimizer_cost:.6e} | "
        f"k(0)={bev.kappa_start:.6e} 1/mm | k_min={bev.kappa_min:.6e} 1/mm | "
        f"R_end={bev.radius_end:.3f} mm | max|Cd~|={bev.max_abs_cd:.5f}"
    )
    print("  [Entry]")
    for i, pt in enumerate(base.curve.points):
        print(f"    P{i}: ({pt[0]:8.4f}, {pt[1]:8.4f}) mm")
    print("  [Exit]")
    for i, pt in enumerate(base.exit_curve.points, start=4):
        print(f"    P{i}: ({pt[0]:8.4f}, {pt[1]:8.4f}) mm")
    for w in bev.warnings:
        print(f"  [WARN] {w}")

    print(f"\n=== Stage 2: Parallel Offset Curves (D={args.offsets}) ===")
    for item in curve_set.offsets:
        ev = item.evaluation
        print(f"\n--- D = {item.offset:+g} mm  (target R = {item.target_radius:g} mm) ---")
        print(
            f"  arc_length={ev.arc_length:.4f} mm | "
            f"e_geom(max/rms)={ev.max_spacing_error:.4f}/{ev.rms_spacing_error:.4f} mm | "
            f"max|dt|={ev.max_abs_delta_t:.4f} ({ev.max_abs_delta_t * 4:.3f} deg @4deg) | "
            f"R_end={ev.radius_end:.3f} mm | k(0)={ev.kappa_start:.6e} 1/mm | "
            f"k_min={ev.kappa_min:.6e} 1/mm | max|Cd~|={ev.max_abs_cd:.4f}"
        )
        print("  [Entry]")
        print(format_relative_points(item.curve))
        print("  [Exit] (origin P4 = (0, 0))")
        for i, pt in enumerate(item.exit_curve.points, start=4):
            print(f"    P{i}: ({pt[0]:8.4f}, {pt[1]:8.4f}) mm")
        for w in ev.warnings:
            print(f"  [WARN] {w}")

    if not args.no_plot or args.save_fig:
        fig = plot_parallel_evaluation(curve_set, n_samples=args.samples, save_path=args.save_fig)
        if not args.no_plot:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    main()
