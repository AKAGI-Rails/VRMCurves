"""円曲線の3次ベジエ近似計算。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bezier import CubicBezier


@dataclass(frozen=True)
class CircularCurveResult:
    """円曲線の計算結果。

    始点 p0 = (0, 0)、始端接線 = (1, 0)、中心 = (0, radius)、
    終点 p3 = (radius * sin(angle), radius * (1 - cos(angle)))。
    座標系はスクリーン左手系（+x 右, +y 下, 時計回り angle > 0）。
    """

    radius: float
    angle: float  # 交角 [deg]
    curve: CubicBezier

    @property
    def arc_length_exact(self) -> float:
        """理論円弧長 R * rad(angle) [mm]。

        Returns:
            理論上の円弧長 [mm]。
        """
        return self.radius * float(np.deg2rad(self.angle))

    def to_dict(self) -> dict[str, object]:
        """JSON シリアライズ可能な辞書表現を返す。

        Returns:
            radius・angle・arc_length_exact・curve を含む辞書。
        """
        return {
            "radius": self.radius,
            "angle": self.angle,
            "arc_length_exact": self.arc_length_exact,
            "curve": self.curve.to_dict(),
        }


def circular_curve(radius: float, angle: float) -> CircularCurveResult:
    """円曲線を近似する3次ベジエ曲線を計算する。

    ハンドル長に L = (4/3) * R * tan(theta / 4) を用いることで、
    中点 t = 0.5 が理論円弧上に厳密に一致し、小角度でも高精度な近似が得られる。

    Args:
        radius: 曲線半径 [mm]（> 0）
        angle: 交角 [deg]（0 < angle < 180）

    Returns:
        計算結果（CircularCurveResult）。

    Raises:
        ValueError: radius <= 0 または angle が範囲外の場合
    """
    r = float(radius)
    ang_deg = float(angle)

    if not np.isfinite(r) or r <= 0.0:
        raise ValueError(f"radius は正の有限値である必要があります: {radius}")
    if not np.isfinite(ang_deg) or not (0.0 < ang_deg < 180.0):
        raise ValueError(f"angle は 0 < angle < 180 の範囲で指定してください: {angle}")

    theta = float(np.deg2rad(ang_deg))
    handle = (4.0 / 3.0) * r * float(np.tan(theta / 4.0))

    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))

    p0 = np.array([0.0, 0.0], dtype=np.float64)
    p1 = np.array([handle, 0.0], dtype=np.float64)
    p3 = np.array([r * sin_t, r * (1.0 - cos_t)], dtype=np.float64)
    p2 = p3 - handle * np.array([cos_t, sin_t], dtype=np.float64)

    curve = CubicBezier.from_points(p0, p1, p2, p3)
    return CircularCurveResult(radius=r, angle=ang_deg, curve=curve)
