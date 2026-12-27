"""NumPy LM ソルバー (_optimize.py) の単体テスト。"""

from __future__ import annotations

import unittest

import numpy as np

from vrmcurves._optimize import least_squares_lm


class TestLeastSquaresLM(unittest.TestCase):
    def test_unconstrained_rosenbrock(self) -> None:
        def residuals(x: np.ndarray) -> np.ndarray:
            return np.array([1.0 - x[0], 10.0 * (x[1] - x[0] ** 2)], dtype=np.float64)

        res = least_squares_lm(residuals, x0=[-1.2, 1.0])
        self.assertTrue(res.success)
        np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-6)
        self.assertLess(res.cost, 1e-12)

    def test_bounded_optimum_at_boundary(self) -> None:
        # 無制約解は (3.0, -2.0) だが、bounds により (2.0, 0.0) に張り付く
        def residuals(x: np.ndarray) -> np.ndarray:
            return np.array([x[0] - 3.0, x[1] + 2.0], dtype=np.float64)

        res = least_squares_lm(residuals, x0=[1.0, 1.0], bounds=([0.0, 0.0], [2.0, 2.0]))
        self.assertTrue(res.success)
        np.testing.assert_allclose(res.x, [2.0, 0.0], atol=1e-8)

    def test_invalid_inputs_raise_value_error(self) -> None:
        def dummy(x: np.ndarray) -> np.ndarray:
            return x

        with self.assertRaises(ValueError):
            least_squares_lm(dummy, x0=[])
        with self.assertRaises(ValueError):
            least_squares_lm(dummy, x0=[1.0, 2.0], bounds=([0.0], [1.0]))
        with self.assertRaises(ValueError):
            least_squares_lm(dummy, x0=[1.0, 2.0], bounds=([2.0, 0.0], [1.0, 3.0]))
