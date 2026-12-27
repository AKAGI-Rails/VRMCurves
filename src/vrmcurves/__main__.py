"""VRMCurves Command Line Interface."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

import numpy as np

from . import (
    CircularCurveResult,
    TransitionCurveSet,
    __version__,
    circular_curve,
    transition_curve_set,
)


def _format_points(
    points: np.ndarray,
    *,
    prefix: str = "P",
    start_index: int = 0,
    indent: str = "    ",
    suffix: str = "",
) -> list[str]:
    """制御点配列を整形した文字列行のリストを返す。"""
    lines: list[str] = []
    for idx, pt in enumerate(points, start=start_index):
        lines.append(f"{indent}{prefix}{idx}{suffix}: ({pt[0]:8.4f}, {pt[1]:8.4f}) mm")
    return lines


def _format_circle_summary(result: CircularCurveResult, *, indent: str = "  ") -> list[str]:
    """円曲線の弧長サマリーと制御点行を返す。"""
    arc_bezier = result.curve.arc_length()
    lines = [
        (
            f"{indent}arc_exact={result.arc_length_exact:.6f} mm | "
            f"arc_bezier={arc_bezier:.6f} mm "
            f"(diff={arc_bezier - result.arc_length_exact:+.6f} mm)"
        )
    ]
    lines.extend(_format_points(result.curve.points, indent=indent))
    return lines


def _format_circle(
    base: CircularCurveResult,
    offset_items: Sequence[tuple[float, CircularCurveResult]] = (),
) -> str:
    """円曲線（基準＋複線オフセット）のテキスト出力を組み立てる。"""
    lines = [f"=== Circular Curve (R={base.radius:g} mm, angle={base.angle:g} deg) ==="]
    lines.extend(_format_circle_summary(base, indent="  "))

    if offset_items:
        offsets_list = [d for d, _ in offset_items]
        lines.append(f"\n=== Parallel Offset Circular Curves (D={offsets_list}) ===")
        for d, res in offset_items:
            lines.append(f"\n--- D = {d:+g} mm  (target R = {res.radius:g} mm) ---")
            lines.extend(_format_circle_summary(res, indent="  "))

    return "\n".join(lines)


def _format_transition(curve_set: TransitionCurveSet) -> str:
    """緩和曲線（第1段階＋第2段階）のテキスト出力を組み立てる。"""
    base = curve_set.base
    bev = base.evaluation
    lines = [
        f"=== Stage 1: Base Transition Curve (R={base.radius:g} mm, angle={base.angle:g} deg) ===",
        (
            f"  arc_length={bev.arc_length:.4f} mm | cost={bev.optimizer_cost:.6e} | "
            f"k(0)={bev.kappa_start:.6e} 1/mm | k_min={bev.kappa_min:.6e} 1/mm | "
            f"R_end={bev.radius_end:.3f} mm | max|Cd~|={bev.max_abs_cd:.5f}"
        ),
        "  [Entry] (t=0: straight/cant 0 -> t=1: R/cant max)",
    ]
    lines.extend(_format_points(base.curve.points, indent="    "))
    lines.append("  [Exit]  (t=0: R/cant max -> t=1: straight/cant 0)")
    lines.extend(_format_points(base.exit_curve.points, start_index=4, indent="    "))
    for w in bev.warnings:
        lines.append(f"  [WARN] {w}")

    if curve_set.offsets:
        offsets_list = [item.offset for item in curve_set.offsets]
        lines.append(f"\n=== Stage 2: Parallel Offset Curves (D={offsets_list}) ===")
        for item in curve_set.offsets:
            ev = item.evaluation
            lines.append(f"\n--- D = {item.offset:+g} mm  (target R = {item.target_radius:g} mm) ---")
            lines.append(
                f"  arc_length={ev.arc_length:.4f} mm | "
                f"e_geom(max/rms)={ev.max_spacing_error:.4f}/{ev.rms_spacing_error:.4f} mm | "
                f"max|dt|={ev.max_abs_delta_t:.4f} ({ev.max_abs_delta_t * 4:.3f} deg @4deg) | "
                f"R_end={ev.radius_end:.3f} mm | k(0)={ev.kappa_start:.6e} 1/mm | "
                f"k_min={ev.kappa_min:.6e} 1/mm | max|Cd~|={ev.max_abs_cd:.4f}"
            )
            lines.append("  [Entry]")
            lines.extend(_format_points(item.relative_points, prefix="dq", indent="  ", suffix="(rel)"))
            lines.append("  [Exit] (origin P4 = (0, 0))")
            lines.extend(_format_points(item.exit_curve.points, start_index=4, indent="    "))
            for w in ev.warnings:
                lines.append(f"  [WARN] {w}")

    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vrmcurves",
        description="VRMCurves - VRMのフレキシブル部品向け曲線計算ツール",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"vrmcurves {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_circle = subparsers.add_parser("circle", help="円曲線を計算する（複線オフセット対応）")
    p_circle.add_argument("-R", "--radius", type=float, required=True, help="基準半径 R [mm] (> 0)")
    p_circle.add_argument("-a", "--angle", type=float, required=True, help="交角 [deg] (0 < angle < 180)")
    p_circle.add_argument(
        "-D",
        "--offsets",
        type=float,
        nargs="+",
        default=[],
        help="オフセット距離 D [mm] のリスト (>0: 外線, <0: 内線)",
    )
    p_circle.add_argument("--json", action="store_true", help="JSON 形式で出力する")

    p_trans = subparsers.add_parser("trans", help="緩和曲線を計算する（複線オフセット対応）")
    p_trans.add_argument("-R", "--radius", type=float, required=True, help="基準半径 R [mm] (> 0)")
    p_trans.add_argument("-a", "--angle", type=float, required=True, help="交角 [deg] (0 < angle < 90)")
    p_trans.add_argument(
        "-D",
        "--offsets",
        type=float,
        nargs="+",
        default=[],
        help="オフセット距離 D [mm] のリスト (>0: 外線, <0: 内線)",
    )
    p_trans.add_argument("--json", action="store_true", help="JSON 形式で出力する")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI エントリポイント。

    Args:
        argv: コマンドライン引数のシーケンス（省略時は sys.argv[1:] を使用）。

    Returns:
        終了コード（正常終了時 0、ValueError / RuntimeError 時 1）。
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "circle":
            base_circle = circular_curve(radius=args.radius, angle=args.angle)
            offset_items = [
                (d, circular_curve(radius=args.radius + d, angle=args.angle))
                for d in args.offsets
            ]
            if args.json:
                if offset_items:
                    payload = {
                        "base": base_circle.to_dict(),
                        "offsets": [
                            {"offset": d, **res.to_dict()} for d, res in offset_items
                        ],
                    }
                else:
                    payload = base_circle.to_dict()
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            else:
                print(_format_circle(base_circle, offset_items))
        elif args.command == "trans":
            curve_set = transition_curve_set(
                radius=args.radius,
                angle=args.angle,
                offsets=args.offsets,
            )
            if args.json:
                print(json.dumps(curve_set.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(_format_transition(curve_set))
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
