"""NumPy のみで動作する境界制約付き非線形最小二乗ソルバー。

外部依存を NumPy のみに抑えつつ、小〜中規模の最小二乗問題
    min_{lb <= x <= ub}  0.5 * ||r(x)||_2^2
を Levenberg-Marquardt 法（減衰付き Gauss-Newton 法）で解く。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LeastSquaresResult:
    """最小二乗ソルバーの計算結果。"""

    x: np.ndarray
    cost: float
    success: bool
    message: str
    nit: int
    nfev: int


def least_squares_lm(
    residuals_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray | Sequence[float],
    bounds: tuple[np.ndarray | Sequence[float], np.ndarray | Sequence[float]] | None = None,
    *,
    max_iter: int = 100,
    ftol: float = 1e-12,
    xtol: float = 1e-10,
    gtol: float = 1e-10,
) -> LeastSquaresResult:
    """境界制約付き非線形最小二乗問題を Levenberg-Marquardt 法で解く。

    Args:
        residuals_fn: 残差ベクトル r(x) を返す関数。
        x0: 初期推定値（1次元配列）。
        bounds: (lb, ub) のタプル。省略時は無制約（-inf, +inf）。
        max_iter: 最大反復回数。
        ftol: 目的関数の相対減少量による収束判定閾値。
        xtol: ステップ幅による収束判定閾値。
        gtol: 勾配最大絶対値による収束判定閾値。

    Returns:
        LeastSquaresResult: 最適解・コスト・収束状態。
    """
    z = np.asarray(x0, dtype=np.float64).copy()
    if z.ndim != 1 or z.size == 0:
        raise ValueError("x0 は空でない 1 次元配列である必要があります。")

    n = z.size
    if bounds is None:
        lb = np.full(n, -np.inf, dtype=np.float64)
        ub = np.full(n, np.inf, dtype=np.float64)
    else:
        lb = np.asarray(bounds[0], dtype=np.float64)
        ub = np.asarray(bounds[1], dtype=np.float64)
        if lb.shape != (n,) or ub.shape != (n,):
            raise ValueError("bounds の形状は x0 と一致している必要があります。")
        if np.any(lb > ub):
            raise ValueError("bounds は lb <= ub を満たす必要があります。")

    z = np.clip(z, lb, ub)
    r = np.asarray(residuals_fn(z), dtype=np.float64)
    nfev = 1
    cost = 0.5 * float(np.dot(r, r))

    eps_jac = math.sqrt(float(np.finfo(np.float64).eps))
    lam = 1e-3

    for it in range(1, max_iter + 1):
        # 前進（上限付近では後退）差分による数値ヤコビアン
        jac = np.empty((r.size, n), dtype=np.float64)
        for j in range(n):
            h = eps_jac * max(abs(float(z[j])), 1.0)
            if z[j] + h > ub[j]:
                h = -h
                if z[j] + h < lb[j]:
                    h = 0.5 * (ub[j] - lb[j])
            z_pert = z.copy()
            z_pert[j] += h
            r_pert = np.asarray(residuals_fn(z_pert), dtype=np.float64)
            nfev += 1
            jac[:, j] = (r_pert - r) / h

        grad = jac.T @ r
        if float(np.max(np.abs(grad))) < gtol:
            return LeastSquaresResult(
                x=z, cost=cost, success=True, message="gtol satisfied", nit=it - 1, nfev=nfev
            )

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
                r_cand = np.asarray(residuals_fn(z_cand), dtype=np.float64)
                nfev += 1
                cost_cand = 0.5 * float(np.dot(r_cand, r_cand))
                if cost_cand <= cost:
                    return LeastSquaresResult(
                        x=z_cand,
                        cost=cost_cand,
                        success=True,
                        message="xtol satisfied",
                        nit=it,
                        nfev=nfev,
                    )
                return LeastSquaresResult(
                    x=z, cost=cost, success=True, message="xtol satisfied", nit=it, nfev=nfev
                )

            r_cand = np.asarray(residuals_fn(z_cand), dtype=np.float64)
            nfev += 1
            cost_cand = 0.5 * float(np.dot(r_cand, r_cand))

            if cost_cand < cost:
                d_cost = cost - cost_cand
                z = z_cand
                r = r_cand
                cost = cost_cand
                lam = max(lam / 3.0, 1e-12)
                accepted = True
                if d_cost <= ftol * max(cost, 1.0):
                    return LeastSquaresResult(
                        x=z,
                        cost=cost,
                        success=True,
                        message="ftol satisfied",
                        nit=it,
                        nfev=nfev,
                    )
                break

            lam *= 10.0
            if lam > 1e12:
                return LeastSquaresResult(
                    x=z,
                    cost=cost,
                    success=True,
                    message="damping limit reached",
                    nit=it,
                    nfev=nfev,
                )

        if not accepted:
            break

    return LeastSquaresResult(
        x=z, cost=cost, success=False, message="max_iter exceeded", nit=max_iter, nfev=nfev
    )
