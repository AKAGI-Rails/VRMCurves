"""単線緩和曲線の工学的評価・可視化スクリプト。

vrmcurves.transition_curve() の計算結果を用いて、
  - 左上: xy平面上の曲線形状と制御点
  - 左下: パラメータ t vs 曲線長 l
  - 右上: 曲線長 l vs 曲率 kappa
  - 右下: 曲線長 l vs 無次元カント不足量 Cd~
の 2x2 グラフで確認する。

実行例:
    venv\\Scripts\\python.exe scripts\\tech_test\\eval_transition.py --radius 495 --angle 15
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from vrmcurves import TransitionResult, transition_curve


def plot_transition_evaluation(
    result: TransitionResult,
    n_samples: int = 400,
    save_path: str | None = None,
) -> plt.Figure:
    """単線緩和曲線の評価グラフ（2x2）を描画する。"""
    t = np.linspace(0.0, 1.0, n_samples + 1)
    curve = result.curve
    r = result.radius

    pts = curve.pos(t)
    ctrl = curve.points
    kappa = np.asarray(curve.curvature(t), dtype=np.float64)
    length = curve.arc_lengths(t)
    cd_norm = r * kappa - t

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    ax_xy, ax_kappa = axes[0]
    ax_len, ax_cd = axes[1]

    # 左上: xy平面上の曲線形状と制御点（スクリーン左手系）
    ax_xy.plot(pts[:, 0], pts[:, 1], linewidth=2.2, label="Transition curve P(t)")
    ax_xy.plot(
        ctrl[:, 0],
        ctrl[:, 1],
        linestyle="--",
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

    # 左下: 横軸 t, 縦軸 l（曲線長）
    ax_len.plot(t, length, linewidth=1.8, label="l(t)")
    ax_len.plot(
        [0.0, 1.0],
        [0.0, length[-1]],
        linestyle="--",
        color="gray",
        linewidth=1.1,
        label="Linear reference",
    )
    ax_len.set_title("Arc Length vs Parameter t")
    ax_len.set_xlabel("t")
    ax_len.set_ylabel("l [mm]")
    ax_len.grid(True, alpha=0.3)
    ax_len.legend(loc="best", fontsize=8)

    # 右上: 横軸 l（曲線長）, 縦軸 kappa（曲率）
    ax_kappa.plot(length, kappa, linewidth=1.8, label="kappa(l)")
    ax_kappa.axhline(1.0 / r, color="tab:orange", linewidth=1.0, linestyle="--", label="1/R (target end)")
    ax_kappa.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_kappa.set_title("Curvature vs Arc Length")
    ax_kappa.set_xlabel("l [mm]")
    ax_kappa.set_ylabel("kappa [1/mm]")
    ax_kappa.grid(True, alpha=0.3)
    ax_kappa.legend(loc="best", fontsize=8)

    # 右下: 横軸 l（曲線長）, 縦軸 Cd~（無次元カント不足量）
    ax_cd.plot(length, cd_norm, linewidth=1.8, label="Cd~ = R * kappa(l) - t")
    ax_cd.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_cd.set_title("Dimensionless Cant Deficiency vs Arc Length")
    ax_cd.set_xlabel("l [mm]")
    ax_cd.set_ylabel("Cd~ [-]")
    ax_cd.grid(True, alpha=0.3)
    ax_cd.legend(loc="best", fontsize=8)

    fig.suptitle(
        f"Transition Curve Evaluation  "
        f"(R = {r:g} mm, angle = {result.angle:g} deg, arc length = {length[-1]:.2f} mm)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="単線緩和曲線の工学的評価・可視化")
    parser.add_argument("--radius", "-R", type=float, default=495.0, help="目標半径 R [mm] (default: 495)")
    parser.add_argument("--angle", "-a", type=float, default=15.0, help="交角 [deg] (default: 15)")
    parser.add_argument("--samples", type=int, default=400, help="評価プロットの分割数 (default: 400)")
    parser.add_argument("--no-plot", action="store_true", help="matplotlib ウィンドウを表示しない")
    parser.add_argument("--save-fig", type=str, default=None, help="グラフ保存先パス")
    args = parser.parse_args()

    result = transition_curve(radius=args.radius, angle=args.angle)
    ev = result.evaluation

    print(f"=== Transition Curve (R={result.radius:g} mm, angle={result.angle:g} deg) ===")
    print(
        f"  arc_length={ev.arc_length:.4f} mm | cost={ev.optimizer_cost:.6e} | "
        f"k(0)={ev.kappa_start:.6e} 1/mm | k_min={ev.kappa_min:.6e} 1/mm | "
        f"R_end={ev.radius_end:.4f} mm | max|Cd~|={ev.max_abs_cd:.5f}"
    )
    print("  [Entry] (t=0: straight/cant 0 -> t=1: R/cant max)")
    for i, pt in enumerate(result.curve.points):
        print(f"    P{i}: ({pt[0]:8.4f}, {pt[1]:8.4f}) mm")
    print("  [Exit]  (t=0: R/cant max -> t=1: straight/cant 0)")
    for i, pt in enumerate(result.exit_curve.points, start=4):
        print(f"    P{i}: ({pt[0]:8.4f}, {pt[1]:8.4f}) mm")
    for w in ev.warnings:
        print(f"  [WARN] {w}")

    if not args.no_plot or args.save_fig:
        fig = plot_transition_evaluation(result, n_samples=args.samples, save_path=args.save_fig)
        if not args.no_plot:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    main()
