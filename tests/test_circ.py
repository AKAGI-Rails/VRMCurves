"""円曲線 API (circular_curve) の単体テスト。"""

from __future__ import annotations

import json
import unittest

import numpy as np

from vrmcurves import circular_curve


class TestCircularCurve(unittest.TestCase):
    def test_endpoints_and_tangents_screen_lhs(self) -> None:
        # 参考値: I.MAGIC 標準半径 495 mm
        for angle in (7.5, 15.0, 30.0, 45.0, 60.0, 90.0):
            with self.subTest(angle=angle):
                res = circular_curve(495.0, angle)
                theta = np.deg2rad(angle)
                c = res.curve
                np.testing.assert_allclose(c.p0, [0.0, 0.0], atol=1e-12)
                np.testing.assert_allclose(
                    c.p3,
                    [495.0 * np.sin(theta), 495.0 * (1.0 - np.cos(theta))],
                    atol=1e-12,
                )
                np.testing.assert_allclose(c.unit_tangent(0.0), [1.0, 0.0], atol=1e-12)
                np.testing.assert_allclose(
                    c.unit_tangent(1.0),
                    [np.cos(theta), np.sin(theta)],
                    atol=1e-12,
                )
                # 右カーブなので曲率は正
                self.assertGreater(float(c.curvature(0.5)), 0.0)

    def test_midpoint_lies_on_exact_circle(self) -> None:
        res = circular_curve(835.0, 45.0)
        mid = res.curve.pos(0.5)
        dist = float(np.hypot(mid[0], mid[1] - 835.0))
        self.assertAlmostEqual(dist, 835.0, places=9)

    def test_handle_length_and_symmetry(self) -> None:
        res_45 = circular_curve(495.0, 45.0)
        c = res_45.curve
        expected_h = (4.0 / 3.0) * 495.0 * float(np.tan(np.deg2rad(45.0) / 4.0))
        self.assertAlmostEqual(float(np.linalg.norm(c.p1 - c.p0)), expected_h, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(c.p3 - c.p2)), expected_h, places=12)
        np.testing.assert_allclose(c.relative_points, c.points, atol=1e-12)

        # 90 deg では標準定数 4/3*(sqrt(2)-1)*R に一致
        res_90 = circular_curve(495.0, 90.0)
        expected_h90 = (4.0 / 3.0) * (np.sqrt(2.0) - 1.0) * 495.0
        self.assertAlmostEqual(float(np.linalg.norm(res_90.curve.p1 - res_90.curve.p0)), expected_h90, places=12)

        # 曲率の対称性と正値性
        t = np.linspace(0.0, 1.0, 101)
        kappa = np.asarray(c.curvature(t), dtype=np.float64)
        self.assertTrue(np.all(kappa > 0.0))
        np.testing.assert_allclose(kappa, kappa[::-1], atol=1e-12)

    def test_radius_error_bounds(self) -> None:
        t = np.linspace(0.0, 1.0, 401)
        for angle, limit in ((15.0, 1e-4), (30.0, 1e-3), (45.0, 5e-3), (90.0, 0.2), (120.0, 1.0)):
            with self.subTest(angle=angle):
                res = circular_curve(495.0, angle)
                pts = res.curve.pos(t)
                rad_err = float(np.max(np.abs(np.hypot(pts[:, 0], pts[:, 1] - 495.0) - 495.0)))
                self.assertLess(rad_err, limit)

    def test_arc_length_close_to_exact(self) -> None:
        res = circular_curve(495.0, 30.0)
        self.assertAlmostEqual(res.curve.arc_length(), res.arc_length_exact, delta=1e-3)

    def test_to_dict_json_serializable(self) -> None:
        res = circular_curve(495.0, 15.0)
        loaded = json.loads(json.dumps(res.to_dict()))
        self.assertEqual(loaded["radius"], 495.0)
        self.assertEqual(loaded["angle"], 15.0)
        self.assertAlmostEqual(loaded["arc_length_exact"], res.arc_length_exact)

    def test_invalid_inputs(self) -> None:
        for radius, angle in (
            (0.0, 15.0),
            (-495.0, 15.0),
            (np.nan, 15.0),
            (np.inf, 15.0),
            (495.0, 0.0),
            (495.0, -15.0),
            (495.0, 180.0),
            (495.0, 200.0),
            (495.0, np.inf),
        ):
            with self.subTest(radius=radius, angle=angle):
                with self.assertRaises(ValueError):
                    circular_curve(radius, angle)


if __name__ == "__main__":
    unittest.main()
