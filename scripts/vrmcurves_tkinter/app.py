"""VRMCurves Tkinter GUI アプリケーション。

タブで「円曲線」と「緩和曲線（単線・複線オフセット対応）」を切り替え、
ハンドル座標（制御点）の表示および 2x2 の工学的チェック用グラフを描画する。

実行例:
    venv\\Scripts\\python.exe scripts\\vrmcurves_tkinter\\app.py
"""

from __future__ import annotations

import re
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from vrmcurves import (
    CircularCurveResult,
    CubicBezier,
    TransitionCurveSet,
    circular_curve,
    transition_curve_set,
)


def _parse_float(raw: str, label: str) -> float:
    """文字列を有限の float に変換する。

    Args:
        raw: 入力文字列。
        label: エラーメッセージ用の項目名。

    Returns:
        変換後の数値。

    Raises:
        ValueError: 数値に変換できない場合、または有限でない場合。
    """
    text = raw.strip()
    if not text:
        raise ValueError(f"{label} を入力してください。")
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"{label} は数値で入力してください: {raw!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"{label} は有限な数値で入力してください: {raw!r}")
    return value


def _parse_offsets(raw: str) -> list[float]:
    """空白・カンマ区切りのオフセット距離文字列を float リストに変換する。

    Args:
        raw: 入力文字列（例: "-34 34 68" または "-34, 34"）。

    Returns:
        オフセット距離 D [mm] のリスト。空入力時は空リスト。

    Raises:
        ValueError: 数値以外のトークンが含まれる場合、または有限でない場合。
    """
    text = raw.strip()
    if not text:
        return []
    tokens = [tok for tok in re.split(r"[\s,、]+", text) if tok]
    offsets: list[float] = []
    for tok in tokens:
        try:
            val = float(tok)
        except ValueError as exc:
            raise ValueError(f"オフセット距離 D は数値で入力してください: {tok!r}") from exc
        if not np.isfinite(val):
            raise ValueError(f"オフセット距離 D は有限値で入力してください: {tok!r}")
        offsets.append(val)
    return offsets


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


def _format_points(
    points: np.ndarray,
    *,
    prefix: str = "P",
    start_index: int = 0,
    indent: str = "  ",
    suffix: str = "",
) -> list[str]:
    """制御点配列を整形した文字列リストに変換する。"""
    return [
        f"{indent}{prefix}{idx}{suffix}: ({pt[0]:9.4f}, {pt[1]:9.4f}) mm"
        for idx, pt in enumerate(points, start=start_index)
    ]


def _format_circle_text(
    base: CircularCurveResult,
    offset_items: list[tuple[float, CircularCurveResult]],
) -> str:
    """円曲線タブの結果表示テキストを生成する。"""
    arc_b = base.curve.arc_length()
    lines = [
        f"=== Circular Curve (R={base.radius:g} mm, angle={base.angle:g} deg) ===",
        (
            f"  arc_exact={base.arc_length_exact:.6f} mm | "
            f"arc_bezier={arc_b:.6f} mm (diff={arc_b - base.arc_length_exact:+.6f} mm)"
        ),
    ]
    lines.extend(_format_points(base.curve.points, indent="  "))

    if offset_items:
        d_list = [d for d, _ in offset_items]
        lines.append(f"\n=== Parallel Offset Circular Curves (D={d_list}) ===")
        for d, res in offset_items:
            arc_o = res.curve.arc_length()
            lines.append(f"\n--- D = {d:+g} mm  (target R = {res.radius:g} mm) ---")
            lines.append(
                f"  arc_exact={res.arc_length_exact:.6f} mm | "
                f"arc_bezier={arc_o:.6f} mm (diff={arc_o - res.arc_length_exact:+.6f} mm)"
            )
            lines.extend(_format_points(res.curve.points, indent="  "))

    return "\n".join(lines)


def _format_transition_text(curve_set: TransitionCurveSet) -> str:
    """緩和曲線タブの結果表示テキストを生成する。"""
    base = curve_set.base
    bev = base.evaluation
    lines = [
        f"=== Stage 1: Base Transition Curve (R={base.radius:g} mm, angle={base.angle:g} deg) ===",
        (
            f"  arc_length={bev.arc_length:.4f} mm | cost={bev.optimizer_cost:.6e}\n"
            f"  k(0)={bev.kappa_start:.6e} 1/mm | k_min={bev.kappa_min:.6e} 1/mm\n"
            f"  R_end={bev.radius_end:.3f} mm | max|Cd~|={bev.max_abs_cd:.5f}"
        ),
        "  [Entry] (t=0: straight/cant 0 -> t=1: R/cant max)",
    ]
    lines.extend(_format_points(base.curve.points, indent="    "))
    lines.append("  [Exit]  (t=0: R/cant max -> t=1: straight/cant 0)")
    lines.extend(_format_points(base.exit_curve.points, start_index=4, indent="    "))
    for w in bev.warnings:
        lines.append(f"  [WARN] {w}")

    if curve_set.offsets:
        d_list = [item.offset for item in curve_set.offsets]
        lines.append(f"\n=== Stage 2: Parallel Offset Curves (D={d_list}) ===")
        for item in curve_set.offsets:
            ev = item.evaluation
            lines.append(f"\n--- D = {item.offset:+g} mm  (target R = {item.target_radius:g} mm) ---")
            lines.append(
                f"  arc_length={ev.arc_length:.4f} mm | "
                f"e_geom(max/rms)={ev.max_spacing_error:.4f}/{ev.rms_spacing_error:.4f} mm\n"
                f"  max|dt|={ev.max_abs_delta_t:.4f} ({ev.max_abs_delta_t * 4:.3f} deg @4deg) | "
                f"R_end={ev.radius_end:.3f} mm\n"
                f"  k(0)={ev.kappa_start:.6e} 1/mm | k_min={ev.kappa_min:.6e} 1/mm | "
                f"max|Cd~|={ev.max_abs_cd:.4f}"
            )
            lines.append("  [Entry] (q0 relative)")
            lines.extend(_format_points(item.relative_points, prefix="dq", indent="    "))
            lines.append("  [Exit]  (origin P4 = (0, 0))")
            lines.extend(_format_points(item.exit_curve.points, start_index=4, indent="    "))
            for w in ev.warnings:
                lines.append(f"  [WARN] {w}")

    return "\n".join(lines)


class _PlotTabBase(ttk.Frame):
    """入力・結果テキスト・2x2 matplotlib キャンバスを持つタブの基底フレーム。"""

    def __init__(self, master: ttk.Notebook, title: str) -> None:
        super().__init__(master, padding=8)
        self._tab_title = title

        # 左右分割（左: 入力＋結果テキスト、右: グラフ）
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        self.left_frame = ttk.Frame(paned, padding=(0, 0, 8, 0))
        self.right_frame = ttk.Frame(paned)
        paned.add(self.left_frame, weight=1)
        paned.add(self.right_frame, weight=3)

        self.input_frame = ttk.LabelFrame(self.left_frame, text="入力パラメータ", padding=8)
        self.input_frame.pack(fill=tk.X, pady=(0, 8))

        btn_frame = ttk.Frame(self.left_frame)
        btn_frame.pack(fill=tk.X, pady=(0, 8))
        self.calc_button = ttk.Button(btn_frame, text="計算・描画", command=self.calculate)
        self.calc_button.pack(side=tk.LEFT)
        self.copy_button = ttk.Button(btn_frame, text="結果をコピー", command=self._copy_result)
        self.copy_button.pack(side=tk.LEFT, padx=(8, 0))

        self.status_var = tk.StringVar(value="")
        ttk.Label(btn_frame, textvariable=self.status_var, foreground="gray").pack(
            side=tk.RIGHT
        )

        result_frame = ttk.LabelFrame(self.left_frame, text="計算結果（ハンドル座標）", padding=6)
        result_frame.pack(fill=tk.BOTH, expand=True)
        self.result_text = scrolledtext.ScrolledText(
            result_frame,
            width=52,
            height=20,
            font=("Consolas", 9),
            wrap=tk.NONE,
            state=tk.DISABLED,
        )
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # 横スクロールバー
        xscroll = ttk.Scrollbar(result_frame, orient=tk.HORIZONTAL, command=self.result_text.xview)
        xscroll.pack(fill=tk.X)
        self.result_text.configure(xscrollcommand=xscroll.set)

        # matplotlib キャンバス
        self.figure = Figure(figsize=(8.6, 6.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.right_frame)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.right_frame, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.TOP, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def _set_result_text(self, text: str) -> None:
        self.result_text.configure(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", text)
        self.result_text.configure(state=tk.DISABLED)

    def _copy_result(self) -> None:
        text = self.result_text.get("1.0", tk.END).strip()
        if not text:
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.status_var.set("コピーしました")

    def calculate(self) -> None:
        """入力を読み取って計算と描画を更新する（サブクラスで実装）。"""
        raise NotImplementedError


class CircleTab(_PlotTabBase):
    """円曲線モードのタブ。"""

    def __init__(self, master: ttk.Notebook) -> None:
        super().__init__(master, "円曲線")

        self.radius_var = tk.StringVar(value="495")
        self.angle_var = tk.StringVar(value="45")
        self.offsets_var = tk.StringVar(value="")

        self._build_inputs()
        self.calculate()

    def _build_inputs(self) -> None:
        fields = [
            ("基準半径 R [mm]", self.radius_var, "0 < R"),
            ("交角 angle [deg]", self.angle_var, "0 < angle < 180"),
            ("複線間隔 D [mm]", self.offsets_var, "任意・例: -34 34"),
        ]
        for row, (label, var, hint) in enumerate(fields):
            ttk.Label(self.input_frame, text=label).grid(
                row=row, column=0, sticky=tk.W, pady=3
            )
            entry = ttk.Entry(self.input_frame, textvariable=var, width=18)
            entry.grid(row=row, column=1, sticky=tk.EW, padx=(8, 8), pady=3)
            entry.bind("<Return>", lambda _e: self.calculate())
            ttk.Label(self.input_frame, text=hint, foreground="gray").grid(
                row=row, column=2, sticky=tk.W, pady=3
            )
        self.input_frame.columnconfigure(1, weight=1)

    def calculate(self) -> None:
        """円曲線を計算し、座標テキストと 2x2 グラフを更新する。"""
        try:
            radius = _parse_float(self.radius_var.get(), "基準半径 R")
            angle = _parse_float(self.angle_var.get(), "交角 angle")
            offsets = _parse_offsets(self.offsets_var.get())

            base = circular_curve(radius=radius, angle=angle)
            offset_items = [
                (d, circular_curve(radius=radius + d, angle=angle))
                for d in offsets
            ]
        except (ValueError, RuntimeError) as exc:
            messagebox.showerror("入力・計算エラー（円曲線）", str(exc), parent=self)
            self.status_var.set("エラー")
            return

        self._set_result_text(_format_circle_text(base, offset_items))
        self._draw_plots(base, offset_items)
        self.status_var.set("計算完了")

    def _draw_plots(
        self,
        base: CircularCurveResult,
        offset_items: list[tuple[float, CircularCurveResult]],
        n_samples: int = 400,
    ) -> None:
        self.figure.clear()
        ax_xy, ax_kappa = self.figure.add_subplot(2, 2, 1), self.figure.add_subplot(2, 2, 2)
        ax_rerr, ax_kerr = self.figure.add_subplot(2, 2, 3), self.figure.add_subplot(2, 2, 4)

        t = np.linspace(0.0, 1.0, n_samples + 1)
        theta_rad = np.deg2rad(base.angle)
        phi = np.linspace(0.0, theta_rad, n_samples + 1)

        r0 = base.radius
        pts0 = base.curve.pos(t)
        ctrl0 = base.curve.points
        len0 = base.curve.arc_lengths(t)
        kap0 = np.asarray(base.curve.curvature(t), dtype=np.float64)
        exact0 = np.column_stack([r0 * np.sin(phi), r0 * (1.0 - np.cos(phi))])
        rerr0 = np.hypot(pts0[:, 0], pts0[:, 1] - r0) - r0

        ax_xy.plot(exact0[:, 0], exact0[:, 1], "k--", linewidth=1.2, label="Exact circle")
        ax_xy.plot(pts0[:, 0], pts0[:, 1], "k-", linewidth=2.0, label=f"Base P (R={r0:g})")
        ax_xy.plot(
            ctrl0[:, 0],
            ctrl0[:, 1],
            linestyle=":",
            color="gray",
            linewidth=1.0,
            marker="o",
            markersize=4.5,
            markerfacecolor="white",
            label="Control P0..P3",
        )
        for i, (cx, cy) in enumerate(ctrl0):
            ax_xy.annotate(
                f"P{i}",
                (cx, cy),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
            )

        ax_rerr.plot(t, rerr0, "k--", linewidth=1.5, label=f"Base (R={r0:g})")
        ax_kappa.plot(len0, kap0, "k--", linewidth=1.5, label=f"Base (R={r0:g})")
        ax_kappa.axhline(1.0 / r0, color="gray", linewidth=0.9, linestyle=":", label="1/R")
        ax_kerr.plot(len0, r0 * kap0 - 1.0, "k--", linewidth=1.5, label=f"Base (R={r0:g})")

        cmap = matplotlib.colormaps["tab10"]
        for idx, (d, res) in enumerate(offset_items):
            color = cmap(idx % 10)
            rd = res.radius
            tag = f"D={d:+g} (R={rd:g})"
            # 同心円表示のため、基準円弧 (0, R0) 中心に合わせて y 方向へ -D シフト
            shift_y = -d
            pts = res.curve.pos(t) + np.array([0.0, shift_y])
            length = res.curve.arc_lengths(t)
            kap = np.asarray(res.curve.curvature(t), dtype=np.float64)
            rerr = np.hypot(pts[:, 0], pts[:, 1] - r0) - rd

            ax_xy.plot(pts[:, 0], pts[:, 1], color=color, linewidth=1.5, label=tag)
            ax_rerr.plot(t, rerr, color=color, linewidth=1.4, label=tag)
            ax_kappa.plot(length, kap, color=color, linewidth=1.4, label=tag)
            ax_kerr.plot(length, rd * kap - 1.0, color=color, linewidth=1.4, label=tag)

        ax_xy.set_title("Track Geometry (Screen LHS: +y down)")
        ax_xy.set_xlabel("x [mm]")
        ax_xy.set_ylabel("y [mm]")
        ax_xy.invert_yaxis()
        ax_xy.set_aspect("equal", adjustable="datalim")
        ax_xy.grid(True, alpha=0.3)
        ax_xy.legend(fontsize=7, loc="best")

        ax_rerr.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
        ax_rerr.set_title("Radial Error vs t")
        ax_rerr.set_xlabel("t")
        ax_rerr.set_ylabel("radial error [mm]")
        ax_rerr.grid(True, alpha=0.3)
        ax_rerr.legend(fontsize=7, loc="best")

        ax_kappa.set_title("Curvature vs Arc Length")
        ax_kappa.set_xlabel("l [mm]")
        ax_kappa.set_ylabel("kappa [1/mm]")
        ax_kappa.grid(True, alpha=0.3)
        ax_kappa.legend(fontsize=7, loc="best")

        ax_kerr.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
        ax_kerr.set_title("R * kappa - 1 vs Arc Length")
        ax_kerr.set_xlabel("l [mm]")
        ax_kerr.set_ylabel("R * kappa - 1 [-]")
        ax_kerr.grid(True, alpha=0.3)
        ax_kerr.legend(fontsize=7, loc="best")

        self.figure.suptitle(
            f"Circular Curve (R={r0:g} mm, angle={base.angle:g} deg)", fontsize=11
        )
        self.figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        self.canvas.draw()


class TransitionTab(_PlotTabBase):
    """緩和曲線モード（単線・複線オフセット対応）のタブ。"""

    def __init__(self, master: ttk.Notebook) -> None:
        super().__init__(master, "緩和曲線")

        self.radius_var = tk.StringVar(value="835")
        self.angle_var = tk.StringVar(value="15")
        self.offsets_var = tk.StringVar(value="-34 34")

        self._build_inputs()
        self.calculate()

    def _build_inputs(self) -> None:
        fields = [
            ("基準半径 R [mm]", self.radius_var, "0 < R"),
            ("交角 angle [deg]", self.angle_var, "0 < angle < 90"),
            ("複線間隔 D [mm]", self.offsets_var, "任意・例: -34 34 68"),
        ]
        for row, (label, var, hint) in enumerate(fields):
            ttk.Label(self.input_frame, text=label).grid(
                row=row, column=0, sticky=tk.W, pady=3
            )
            entry = ttk.Entry(self.input_frame, textvariable=var, width=18)
            entry.grid(row=row, column=1, sticky=tk.EW, padx=(8, 8), pady=3)
            entry.bind("<Return>", lambda _e: self.calculate())
            ttk.Label(self.input_frame, text=hint, foreground="gray").grid(
                row=row, column=2, sticky=tk.W, pady=3
            )
        self.input_frame.columnconfigure(1, weight=1)

    def calculate(self) -> None:
        """緩和曲線を計算し、座標テキストと 2x2 グラフを更新する。"""
        try:
            radius = _parse_float(self.radius_var.get(), "基準半径 R")
            angle = _parse_float(self.angle_var.get(), "交角 angle")
            offsets = _parse_offsets(self.offsets_var.get())

            curve_set = transition_curve_set(
                radius=radius,
                angle=angle,
                offsets=offsets,
            )
        except (ValueError, RuntimeError) as exc:
            messagebox.showerror("入力・計算エラー（緩和曲線）", str(exc), parent=self)
            self.status_var.set("エラー")
            return

        self._set_result_text(_format_transition_text(curve_set))
        self._draw_plots(curve_set)
        self.status_var.set("計算完了")

    def _draw_plots(
        self,
        curve_set: TransitionCurveSet,
        n_samples: int = 400,
    ) -> None:
        self.figure.clear()
        ax_xy = self.figure.add_subplot(2, 2, 1)
        ax_kappa = self.figure.add_subplot(2, 2, 2)
        ax_bl = self.figure.add_subplot(2, 2, 3)
        ax_cd = self.figure.add_subplot(2, 2, 4)

        base = curve_set.base
        r_base = base.radius
        p_curve = base.curve
        t = np.linspace(0.0, 1.0, n_samples + 1)

        p_pts = p_curve.pos(t)
        p_normal = p_curve.unit_normal(t)
        ctrl = p_curve.points
        len_p = p_curve.arc_lengths(t)
        kap_p = np.asarray(p_curve.curvature(t), dtype=np.float64)

        ax_xy.plot(p_pts[:, 0], p_pts[:, 1], "k-", linewidth=2.0, label=f"Base P (R={r_base:g})")
        ax_kappa.plot(len_p, kap_p, "k--", linewidth=1.3, label=f"Base P (R={r_base:g})")
        ax_cd.plot(len_p, r_base * kap_p - t, "k--", linewidth=1.3, label=f"Base P (R={r_base:g})")

        if not curve_set.offsets:
            # 単線モード: 制御点表示 + 左下は t vs l
            ax_xy.plot(
                ctrl[:, 0],
                ctrl[:, 1],
                linestyle="--",
                color="gray",
                linewidth=1.0,
                marker="o",
                markersize=4.5,
                markerfacecolor="white",
                label="Control P0..P3",
            )
            for i, (cx, cy) in enumerate(ctrl):
                ax_xy.annotate(
                    f"P{i}",
                    (cx, cy),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=8,
                )
            ax_bl.plot(t, len_p, linewidth=1.6, label="l(t)")
            ax_bl.plot(
                [0.0, 1.0],
                [0.0, len_p[-1]],
                linestyle="--",
                color="gray",
                linewidth=1.0,
                label="Linear ref",
            )
            ax_bl.set_title("Arc Length vs Parameter t")
            ax_bl.set_xlabel("t")
            ax_bl.set_ylabel("l [mm]")
            ax_bl.grid(True, alpha=0.3)
            ax_bl.legend(fontsize=7, loc="best")
        else:
            # 複線モード: 左下は t vs 真の複線間隔誤差
            cmap = matplotlib.colormaps["tab10"]
            for idx, item in enumerate(curve_set.offsets):
                color = cmap(idx % 10)
                d = item.offset
                r_target = item.target_radius
                tag = f"D={d:+g} (R={r_target:g})"

                target_pts = p_pts + d * p_normal
                q_pts = item.curve.pos(t)
                len_q = item.curve.arc_lengths(t)
                kap_q = np.asarray(item.curve.curvature(t), dtype=np.float64)
                err_geom = _spacing_error_profile(p_curve, item.curve, d, t)

                ax_xy.plot(
                    target_pts[:, 0],
                    target_pts[:, 1],
                    linestyle=":",
                    color=color,
                    alpha=0.6,
                    linewidth=1.1,
                )
                ax_xy.plot(q_pts[:, 0], q_pts[:, 1], color=color, linewidth=1.5, label=tag)
                ax_bl.plot(t, err_geom, color=color, linewidth=1.5, label=tag)
                ax_kappa.plot(len_q, kap_q, color=color, linewidth=1.5, label=tag)
                ax_cd.plot(len_q, r_target * kap_q - t, color=color, linewidth=1.5, label=tag)

            ax_bl.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
            ax_bl.set_title("True Track Spacing Error vs t")
            ax_bl.set_xlabel("t")
            ax_bl.set_ylabel("error [mm]")
            ax_bl.grid(True, alpha=0.3)
            ax_bl.legend(fontsize=7, loc="best")

        ax_xy.set_title("Track Geometry (Screen LHS: +y down)")
        ax_xy.set_xlabel("x [mm]")
        ax_xy.set_ylabel("y [mm]")
        ax_xy.invert_yaxis()
        ax_xy.set_aspect("equal", adjustable="datalim")
        ax_xy.grid(True, alpha=0.3)
        ax_xy.legend(fontsize=7, loc="best")

        ax_kappa.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
        ax_kappa.axhline(1.0 / r_base, color="tab:orange", linewidth=0.9, linestyle=":", label="1/R_base")
        ax_kappa.set_title("Curvature vs Arc Length")
        ax_kappa.set_xlabel("l [mm]")
        ax_kappa.set_ylabel("kappa [1/mm]")
        ax_kappa.grid(True, alpha=0.3)
        ax_kappa.legend(fontsize=7, loc="best")

        ax_cd.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
        ax_cd.set_title("Dimensionless Cant Deficiency Cd~(l)")
        ax_cd.set_xlabel("l [mm]")
        ax_cd.set_ylabel("Cd~ [-]")
        ax_cd.grid(True, alpha=0.3)
        ax_cd.legend(fontsize=7, loc="best")

        self.figure.suptitle(
            f"Transition Curve (R={r_base:g} mm, angle={base.angle:g} deg)", fontsize=11
        )
        self.figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        self.canvas.draw()


class VRMCurvesApp(tk.Tk):
    """VRMCurves Tkinter GUI のメインウィンドウ。"""

    def __init__(self) -> None:
        super().__init__()
        self.title("VRMCurves - VRM フレキシブルレール曲線計算")
        self.geometry("1280x780")
        self.minsize(960, 620)

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        self.circle_tab = CircleTab(notebook)
        self.transition_tab = TransitionTab(notebook)
        notebook.add(self.circle_tab, text="円曲線 (Circle)")
        notebook.add(self.transition_tab, text="緩和曲線 (Transition)")


def main() -> None:
    """GUI アプリケーションを起動する。"""
    app = VRMCurvesApp()
    app.mainloop()


if __name__ == "__main__":
    main()
