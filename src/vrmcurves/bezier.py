"""3次ベジエ曲線の幾何ユーティリティ。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


EPS = 1e-12


def _as_point(pt: Sequence[float] | npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    arr = np.asarray(pt, dtype=np.float64)
    if arr.shape != (2,):
        raise ValueError(f"制御点は長さ2の座標である必要があります: shape={arr.shape}")
    return arr


@dataclass(frozen=True)
class CubicBezier:
    """2次元3次ベジエ曲線（イミュータブル）。

    座標系は spec_00general.md のスクリーン左手系（+x 右, +y 下, 時計回り angle > 0）。
    長さの単位は mm、曲率の単位は 1/mm。
    """

    points: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        arr = np.array(self.points, dtype=np.float64, copy=True)
        if arr.shape != (4, 2):
            raise ValueError(f"points の shape は (4, 2) である必要があります: shape={arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("制御点に有限でない値 (NaN / Inf) が含まれています。")
        arr.setflags(write=False)
        object.__setattr__(self, "points", arr)

    @classmethod
    def from_points(
        cls,
        p0: Sequence[float] | npt.NDArray[np.float64],
        p1: Sequence[float] | npt.NDArray[np.float64],
        p2: Sequence[float] | npt.NDArray[np.float64],
        p3: Sequence[float] | npt.NDArray[np.float64],
    ) -> CubicBezier:
        """4つの制御点から CubicBezier を生成する。

        Args:
            p0: 始点制御点の座標 (x, y) [mm]。
            p1: 第1ハンドル制御点の座標 (x, y) [mm]。
            p2: 第2ハンドル制御点の座標 (x, y) [mm]。
            p3: 終点制御点の座標 (x, y) [mm]。

        Returns:
            生成された CubicBezier インスタンス。

        Raises:
            ValueError: 各制御点の形状が (2,) でない場合、または NaN / Inf を含む場合。
        """
        pts = np.vstack([_as_point(p0), _as_point(p1), _as_point(p2), _as_point(p3)])
        return cls(pts)

    @property
    def p0(self) -> npt.NDArray[np.float64]:
        """始点制御点 p0（絶対座標）。

        Returns:
            形状 (2,) の読み取り専用座標配列 [mm]。
        """
        return self.points[0]

    @property
    def p1(self) -> npt.NDArray[np.float64]:
        """第1ハンドル制御点 p1（絶対座標）。

        Returns:
            形状 (2,) の読み取り専用座標配列 [mm]。
        """
        return self.points[1]

    @property
    def p2(self) -> npt.NDArray[np.float64]:
        """第2ハンドル制御点 p2（絶対座標）。

        Returns:
            形状 (2,) の読み取り専用座標配列 [mm]。
        """
        return self.points[2]

    @property
    def p3(self) -> npt.NDArray[np.float64]:
        """終点制御点 p3（絶対座標）。

        Returns:
            形状 (2,) の読み取り専用座標配列 [mm]。
        """
        return self.points[3]

    @property
    def origin(self) -> npt.NDArray[np.float64]:
        """始点 p0（絶対座標）。

        Returns:
            形状 (2,) の読み取り専用座標配列 [mm]。
        """
        return self.points[0]

    @property
    def relative_points(self) -> npt.NDArray[np.float64]:
        """p0 を原点 (0, 0) とした相対制御点。

        Returns:
            形状 (4, 2) の読み取り専用座標配列 [mm]。
        """
        rel = self.points - self.points[0]
        rel.setflags(write=False)
        return rel

    @staticmethod
    def _normalize_t(t: float | npt.ArrayLike) -> tuple[npt.NDArray[np.float64], bool]:
        arr = np.asarray(t, dtype=np.float64)
        is_scalar = arr.ndim == 0
        if is_scalar:
            return arr.reshape(1), True
        if arr.ndim != 1:
            raise ValueError(f"t はスカラーまたは1次元配列である必要があります: shape={arr.shape}")
        return arr, False

    def pos(self, t: float | npt.ArrayLike) -> npt.NDArray[np.float64]:
        """曲線上の位置 P(t) [mm] を評価する。

        Args:
            t: パラメータ（スカラーまたは1次元配列）。

        Returns:
            t がスカラーのときは形状 (2,)、配列のときは形状 (N, 2) の座標配列 [mm]。

        Raises:
            ValueError: t がスカラーまたは1次元配列でない場合。
        """
        t_arr, is_scalar = self._normalize_t(t)
        u = 1.0 - t_arr
        p0, p1, p2, p3 = self.points
        out = (
            (u**3)[:, None] * p0
            + (3.0 * (u**2) * t_arr)[:, None] * p1
            + (3.0 * u * (t_arr**2))[:, None] * p2
            + (t_arr**3)[:, None] * p3
        )
        return out[0] if is_scalar else out

    def first_derivative(self, t: float | npt.ArrayLike) -> npt.NDArray[np.float64]:
        """1階微分 P'(t) を評価する。

        Args:
            t: パラメータ（スカラーまたは1次元配列）。

        Returns:
            t がスカラーのときは形状 (2,)、配列のときは形状 (N, 2) の1階微分ベクトル配列。

        Raises:
            ValueError: t がスカラーまたは1次元配列でない場合。
        """
        t_arr, is_scalar = self._normalize_t(t)
        u = 1.0 - t_arr
        p0, p1, p2, p3 = self.points
        out = (
            (3.0 * (u**2))[:, None] * (p1 - p0)
            + (6.0 * u * t_arr)[:, None] * (p2 - p1)
            + (3.0 * (t_arr**2))[:, None] * (p3 - p2)
        )
        return out[0] if is_scalar else out

    def second_derivative(self, t: float | npt.ArrayLike) -> npt.NDArray[np.float64]:
        """2階微分 P''(t) を評価する。

        Args:
            t: パラメータ（スカラーまたは1次元配列）。

        Returns:
            t がスカラーのときは形状 (2,)、配列のときは形状 (N, 2) の2階微分ベクトル配列。

        Raises:
            ValueError: t がスカラーまたは1次元配列でない場合。
        """
        t_arr, is_scalar = self._normalize_t(t)
        u = 1.0 - t_arr
        p0, p1, p2, p3 = self.points
        out = (
            (6.0 * u)[:, None] * (p2 - 2.0 * p1 + p0)
            + (6.0 * t_arr)[:, None] * (p3 - 2.0 * p2 + p1)
        )
        return out[0] if is_scalar else out

    def speed(self, t: float | npt.ArrayLike) -> float | npt.NDArray[np.float64]:
        """速さ ||P'(t)||_2 を評価する。

        Args:
            t: パラメータ（スカラーまたは1次元配列）。

        Returns:
            t がスカラーのときは float、配列のときは形状 (N,) の配列。

        Raises:
            ValueError: t がスカラーまたは1次元配列でない場合。
        """
        t_arr, is_scalar = self._normalize_t(t)
        d1 = self.first_derivative(t_arr)
        out = np.hypot(d1[:, 0], d1[:, 1])
        return float(out[0]) if is_scalar else out

    def curvature(self, t: float | npt.ArrayLike) -> float | npt.NDArray[np.float64]:
        """符号付き曲率 kappa(t) [1/mm] を評価する（右カーブが正）。

        Args:
            t: パラメータ（スカラーまたは1次元配列）。

        Returns:
            t がスカラーのときは float、配列のときは形状 (N,) の曲率配列 [1/mm]。

        Raises:
            ValueError: t がスカラーまたは1次元配列でない場合。
        """
        t_arr, is_scalar = self._normalize_t(t)
        d1 = self.first_derivative(t_arr)
        d2 = self.second_derivative(t_arr)
        cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        sp = np.hypot(d1[:, 0], d1[:, 1])
        out = cross / np.maximum(sp**3, EPS)
        return float(out[0]) if is_scalar else out

    def unit_tangent(self, t: float | npt.ArrayLike) -> npt.NDArray[np.float64]:
        """単位接線ベクトル t(t) を評価する。

        Args:
            t: パラメータ（スカラーまたは1次元配列）。

        Returns:
            t がスカラーのときは形状 (2,)、配列のときは形状 (N, 2) の単位接線ベクトル配列。

        Raises:
            ValueError: t がスカラーまたは1次元配列でない場合。
        """
        t_arr, is_scalar = self._normalize_t(t)
        d1 = self.first_derivative(t_arr)
        sp = np.hypot(d1[:, 0], d1[:, 1])
        out = d1 / np.maximum(sp, EPS)[:, None]
        return out[0] if is_scalar else out

    def unit_normal(self, t: float | npt.ArrayLike) -> npt.NDArray[np.float64]:
        """外側（進行方向左向き）単位法線ベクトル n(t) = (t_y, -t_x) を評価する。

        Args:
            t: パラメータ（スカラーまたは1次元配列）。

        Returns:
            t がスカラーのときは形状 (2,)、配列のときは形状 (N, 2) の単位法線ベクトル配列。

        Raises:
            ValueError: t がスカラーまたは1次元配列でない場合。
        """
        t_arr, is_scalar = self._normalize_t(t)
        ut = self.unit_tangent(t_arr)
        out = np.column_stack([ut[:, 1], -ut[:, 0]])
        return out[0] if is_scalar else out

    def arc_lengths(self, t: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """t 配列（単調増加）に対する台形則の累積弧長 s(t) [mm] を返す。

        Args:
            t: 空でない1次元パラメータ配列。

        Returns:
            形状 (N,) の累積弧長配列 [mm]。

        Raises:
            ValueError: t が空または1次元配列でない場合。
        """
        t_arr = np.asarray(t, dtype=np.float64)
        if t_arr.ndim != 1 or t_arr.size == 0:
            raise ValueError("t は空でない1次元配列である必要があります。")
        sp = np.asarray(self.speed(t_arr), dtype=np.float64)
        s = np.zeros_like(t_arr, dtype=np.float64)
        if t_arr.size > 1:
            dt = np.diff(t_arr)
            s[1:] = np.cumsum(0.5 * (sp[:-1] + sp[1:]) * dt)
        return s

    def arc_length(self, n_samples: int = 400) -> float:
        """台形則による全弧長 [mm] を返す。

        Args:
            n_samples: [0, 1] の分割数（1以上）。

        Returns:
            曲線全体の近似弧長 [mm]。

        Raises:
            ValueError: n_samples が 1 未満の場合。
        """
        if n_samples < 1:
            raise ValueError("n_samples は 1 以上である必要があります。")
        t = np.linspace(0.0, 1.0, n_samples + 1)
        return float(self.arc_lengths(t)[-1])

    def shifted_to_origin(self) -> CubicBezier:
        """p0 を原点 (0, 0) に平行移動した新しい CubicBezier を返す。

        Returns:
            始点が (0, 0) に揃えられた CubicBezier インスタンス。
        """
        return CubicBezier(self.points - self.points[0])

    def to_dict(self) -> dict[str, list[list[float]]]:
        """JSON シリアライズ可能な辞書表現を返す。

        Returns:
            "points" および "relative_points" をキーに持つ辞書。
        """
        return {
            "points": self.points.tolist(),
            "relative_points": self.relative_points.tolist(),
        }
