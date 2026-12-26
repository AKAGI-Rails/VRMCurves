"""円曲線の工学的評価・可視化スクリプト。

vrmcurves.circular_curve() の計算結果を用いて、
  - 左上: xy平面上の理論円弧・ベジエ近似曲線と制御点
  - 左下: パラメータ t vs 半径誤差 Δr(t) = ||P(t) - C|| - R
  - 右上: 曲線長 l vs 曲率 kappa(l)
  - 右下: 曲線長 l vs 無次元曲率偏差 R * kappa(l) - 1
の 2x2 グラフで確認する。

実行例:
    venv\\Scripts\\python.exe scripts\\tech_test\\eval_circle.py --radius 495 --angle 45
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from vrmcurves import CircularCurveResult, circular_curve


def plot_circle_evaluation(
    result: CircularCurveResult,
    n_samples: int = 400,
    save_path: str | None = None,
) -> plt.Figure:
    """円曲線の評価グラフ（2x2）を描画する。"""
    t = np.linspace(0.0, 1.0, n_samples + 1)
    curve = result.curve
    r = result.radius
    theta_rad = np.deg2rad(result.angle)

    pts = curve.pos(t)
    ctrl = curve.points
    length = curve.arc_lengths(t)
    kappa = np.asarray(curve.curvature(t), dtype=np.float64)

    center = np.array([0.0, r], dtype=np.float64)
    rad_err = np.hypot(pts[:, 0] - center[0], pts[:, 1] - center[1]) - r
    kappa_err_norm = r * kappa - 1.0

    # 理論円弧
    phi = np.linspace(0.0, theta_rad, n_samples + 1)
    exact_arc = np.column_stack([r * np.sin(phi), r * (1.0 - np.cos(phi))])

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    ax_xy, ax_kappa = axes[0]
    ax_rerr, ax_kerr = axes[1]

    # 左上: xy平面上の曲線形状と制御点（スクリーン左手系）
    ax_xy.plot(exact_arc[:, 0], exact_arc[:, 1], "k--", linewidth=1.3, label="Exact circle")
    ax_xy.plot(pts[:, 0], pts[:, 1], linewidth=2.0, label="Bezier approx P(t)")
    ax_xy.plot(
        ctrl[:, 0],
        ctrl[:, 1],
        linestyle=":",
        color="gray",
        linewidth=1.1,
        marker="o",
        markersize=5.5,
        markerfacecolor="white",
        label="Control polygon",
    )
    for i, (cx, cy) in enumerate(ctrl):
        ax_xy.annotate(
            f"P{i}",
            (cx, cy),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=9,
        )
    ax_xy.set_title("Track Geometry (Screen LHS: +y down)")
    ax_xy.set_xlabel("x [mm]")
    ax_xy.set_ylabel("y [mm]")
    ax_xy.invert_yaxis()
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(loc="best", fontsize=8)

    # 左下: 横軸 t, 縦軸 半径誤差 Δr(t)
    ax_rerr.plot(t, rad_err, linewidth=1.8, label="||P(t) - C|| - R")
    ax_rerr.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_rerr.set_title("Radial Error vs Parameter t")
    ax_rerr.set_xlabel("t")
    ax_rerr.set_ylabel("radial error [mm]")
    ax_rerr.grid(True, alpha=0.3)
    ax_rerr.legend(loc="best", fontsize=8)

    # 右上: 横軸 l, 縦軸 曲率 kappa(l)
    ax_kappa.plot(length, kappa, linewidth=1.8, label="kappa(l)")
    ax_kappa.axhline(1.0 / r, color="tab:orange", linewidth=1.1, linestyle="--", label="1/R (exact)")
    ax_kappa.set_title("Curvature vs Arc Length")
    ax_kappa.set_xlabel("l [mm]")
    ax_kappa.set_ylabel("kappa [1/mm]")
    ax_kappa.grid(True, alpha=0.3)
    ax_kappa.legend(loc="best", fontsize=8)

    # 右下: 横軸 l, 縦軸 無次元曲率偏差 R*kappa(l) - 1
    ax_kerr.plot(length, kappa_err_norm, color="tab:green", linewidth=1.8, label="R * kappa(l) - 1")
    ax_kerr.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_kerr.set_title("Dimensionless Curvature Deviation vs Arc Length")
    ax_kerr.set_xlabel("l [mm]")
    ax_kerr.set_ylabel("R * kappa - 1 [-]")
    ax_kerr.grid(True, alpha=0.3)
    ax_kerr.legend(loc="best", fontsize=8)

    fig.suptitle(
        f"Circular Curve Evaluation  "
        f"(R = {r:g} mm, angle = {result.angle:g} deg, arc length = {length[-1]:.3f} mm)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="円曲線の工学的評価・可視化")
    parser.add_argument("--radius", "-R", type=float, default=495.0, help="曲線半径 R [mm] (default: 495)")
    parser.add_argument("--angle", "-a", type=float, default=45.0, help="交角 [deg] (default: 45)")
    parser.add_argument("--samples", type=int, default=400, help="評価プロットの分割数 (default: 400)")
    parser.add_argument("--no-plot", action="store_true", help="matplotlib ウィンドウを表示しない")
    parser.add_argument("--save-fig", type=str, default=None, help="グラフ保存先パス")
    args = parser.parse_args()

    result = circular_curve(radius=args.radius, angle=args.angle)
    t = np.linspace(0.0, 1.0, args.samples + 1)
    pts = result.curve.pos(t)
    kappa = np.asarray(result.curve.curvature(t), dtype=np.float64)
    arc_len = result.curve.arc_length(args.samples)
    rad_err = float(np.max(np.abs(np.hypot(pts[:, 0], pts[:, 1] - result.radius) - result.radius)))
    max_k_dev = float(np.max(np.abs(result.radius * kappa - 1.0)))

    print(f"=== Circular Curve (R={result.radius:g} mm, angle={result.angle:g} deg) ===")
    print(
        f"  arc_exact={result.arc_length_exact:.6f} mm | arc_bezier={arc_len:.6f} mm "
        f"(diff={arc_len - result.arc_length_exact:+.6f} mm) | "
        f"max_radial_err={rad_err:.6f} mm | max|R*kappa-1|={max_k_dev:.6e}"
    )
    for i, pt in enumerate(result.curve.points):
        print(f"  P{i}: ({pt[0]:8.4f}, {pt[1]:8.4f}) mm")

    if not args.no_plot or args.save_fig:
        fig = plot_circle_evaluation(result, n_samples=args.samples, save_path=args.save_fig)
        if not args.no_plot:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    main()
