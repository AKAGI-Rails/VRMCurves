"""CubicBezier の単体テスト。"""

from __future__ import annotations

import json
import unittest

import numpy as np

from vrmcurves import CubicBezier


class TestCubicBezier(unittest.TestCase):
    def setUp(self) -> None:
        self.line = CubicBezier.from_points([0, 0], [10, 0], [20, 0], [30, 0])
        self.shifted_line = CubicBezier.from_points([5, -3], [15, -3], [25, -3], [35, -3])

    def test_immutability(self) -> None:
        with self.assertRaises(ValueError):
            self.line.points[0, 0] = 999.0

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            CubicBezier(np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            CubicBezier.from_points([0, 0, 0], [1, 0], [2, 0], [3, 0])
        with self.assertRaises(ValueError):
            CubicBezier.from_points([0, np.nan], [1, 0], [2, 0], [3, 0])
        with self.assertRaises(ValueError):
            self.line.pos(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            self.line.arc_lengths([])
        with self.assertRaises(ValueError):
            self.line.arc_length(0)

    def test_straight_line_geometry(self) -> None:
        np.testing.assert_allclose(self.line.pos(0.0), [0.0, 0.0])
        np.testing.assert_allclose(self.line.pos(0.5), [15.0, 0.0])
        np.testing.assert_allclose(self.line.pos(1.0), [30.0, 0.0])
        np.testing.assert_allclose(self.line.first_derivative(0.5), [30.0, 0.0])
        np.testing.assert_allclose(self.line.second_derivative(0.5), [0.0, 0.0])
        self.assertAlmostEqual(float(self.line.speed(0.25)), 30.0)
        self.assertAlmostEqual(float(self.line.curvature(0.5)), 0.0)
        np.testing.assert_allclose(self.line.unit_tangent(0.5), [1.0, 0.0])
        # スクリーン左手系で進行方向右(+x)に対する外側(左向き)法線は (0, -1)
        np.testing.assert_allclose(self.line.unit_normal(0.5), [0.0, -1.0])
        self.assertAlmostEqual(self.line.arc_length(), 30.0, places=9)

    def test_vectorized_evaluation(self) -> None:
        t = np.linspace(0.0, 1.0, 11)
        pts = self.line.pos(t)
        self.assertEqual(pts.shape, (11, 2))
        self.assertEqual(self.line.first_derivative(t).shape, (11, 2))
        self.assertEqual(self.line.second_derivative(t).shape, (11, 2))
        self.assertEqual(np.asarray(self.line.speed(t)).shape, (11,))
        self.assertEqual(np.asarray(self.line.curvature(t)).shape, (11,))
        self.assertEqual(self.line.unit_tangent(t).shape, (11, 2))
        self.assertEqual(self.line.unit_normal(t).shape, (11, 2))
        s = self.line.arc_lengths(t)
        np.testing.assert_allclose(s, 30.0 * t, atol=1e-9)

    def test_relative_and_shifted(self) -> None:
        np.testing.assert_allclose(self.shifted_line.origin, [5.0, -3.0])
        np.testing.assert_allclose(self.shifted_line.relative_points, self.line.points)
        shifted = self.shifted_line.shifted_to_origin()
        np.testing.assert_allclose(shifted.points, self.line.points)

    def test_to_dict_json_serializable(self) -> None:
        payload = self.shifted_line.to_dict()
        dumped = json.dumps(payload)
        loaded = json.loads(dumped)
        self.assertEqual(len(loaded["points"]), 4)
        self.assertEqual(loaded["relative_points"][0], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
