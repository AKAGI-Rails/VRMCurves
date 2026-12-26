"""緩和曲線 API (transition_curve / offset_transition_curve / transition_curve_set) のテスト。"""

from __future__ import annotations

import json
import unittest

import numpy as np

from vrmcurves import (
    TransitionOptions,
    offset_transition_curve,
    transition_curve,
    transition_curve_set,
)


class TestTransitionCurve(unittest.TestCase):
    def test_stage1_invariants(self) -> None:
        # 参考値: I.MAGIC 標準 495 / 大半径 835 / ポイント相当
        for radius, angle in ((257.0, 15.0), (495.0, 15.0), (835.0, 15.0), (835.0, 30.0)):
            with self.subTest(radius=radius, angle=angle):
                res = transition_curve(radius, angle)
                c = res.curve
                theta = np.deg2rad(angle)

                np.testing.assert_allclose(c.p0, [0.0, 0.0], atol=1e-12)
                self.assertAlmostEqual(float(c.p1[1]), 0.0, places=12)
                self.assertAlmostEqual(float(c.p2[1]), 0.0, places=12)
                np.testing.assert_allclose(c.unit_tangent(0.0), [1.0, 0.0], atol=1e-12)
                np.testing.assert_allclose(
                    c.unit_tangent(1.0),
                    [np.cos(theta), np.sin(theta)],
                    atol=1e-12,
                )

                # 始端曲率 0、終端曲率 1/R、全区間非負
                self.assertAlmostEqual(res.evaluation.kappa_start, 0.0, places=10)
                self.assertAlmostEqual(res.evaluation.kappa_end, 1.0 / radius, places=10)
                self.assertAlmostEqual(res.evaluation.radius_end, radius, delta=1e-6)
                self.assertGreaterEqual(res.evaluation.kappa_min, -1e-10)
                self.assertEqual(res.evaluation.warnings, ())

    def test_stage1_matches_spec_example(self) -> None:
        res = transition_curve(495.0, 15.0)
        np.testing.assert_allclose(res.curve.p1, [83.7390, 0.0], atol=1e-3)
        np.testing.assert_allclose(res.curve.p2, [171.9186, 0.0], atol=1e-3)
        np.testing.assert_allclose(res.curve.p3, [255.7453, 22.4613], atol=1e-3)
        np.testing.assert_allclose(res.exit_curve.p0, [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(res.exit_curve.p1, [83.8268, -22.4613], atol=1e-3)
        np.testing.assert_allclose(res.exit_curve.p2, [172.0064, -22.4613], atol=1e-3)
        np.testing.assert_allclose(res.exit_curve.p3, [255.7453, -22.4613], atol=1e-3)
        self.assertLess(res.evaluation.max_abs_cd, 0.01)

    def test_exit_curve_invariants(self) -> None:
        base = transition_curve(835.0, 15.0)
        inner = offset_transition_curve(base, -34.0)
        t = np.linspace(0.0, 1.0, 201)
        theta = np.deg2rad(15.0)

        for label, result, expected_r in (("base", base, 835.0), ("inner", inner, 801.0)):
            with self.subTest(label=label):
                ex = result.exit_curve
                np.testing.assert_allclose(ex.p0, [0.0, 0.0], atol=1e-12)
                # 接線角: -theta -> 0 deg（右カーブを維持したまま逓減）
                np.testing.assert_allclose(
                    ex.unit_tangent(0.0), [np.cos(-theta), np.sin(-theta)], atol=1e-12
                )
                np.testing.assert_allclose(ex.unit_tangent(1.0), [1.0, 0.0], atol=1e-12)
                # 曲率: 入口側の完全逆順（符号も同じ）
                k_entry = np.asarray(result.curve.curvature(t), dtype=np.float64)
                k_exit = np.asarray(ex.curvature(t), dtype=np.float64)
                np.testing.assert_allclose(k_exit, k_entry[::-1], atol=1e-14)
                self.assertAlmostEqual(float(ex.curvature(0.0)), 1.0 / expected_r, places=10)
                self.assertAlmostEqual(float(ex.curvature(1.0)), 0.0, places=12)

    def test_stage1_invalid_inputs(self) -> None:
        for radius, angle in ((0.0, 15.0), (-10.0, 15.0), (495.0, 0.0), (495.0, 90.0), (495.0, -5.0)):
            with self.subTest(radius=radius, angle=angle):
                with self.assertRaises(ValueError):
                    transition_curve(radius, angle)

        with self.assertRaises(ValueError):
            transition_curve(495.0, 15.0, options=TransitionOptions(n_samples=1))
        with self.assertRaises(ValueError):
            transition_curve(495.0, 15.0, options=TransitionOptions(w_end=-1.0))

    def test_stage2_zero_offset_recovers_base(self) -> None:
        base = transition_curve(835.0, 15.0)
        zero = offset_transition_curve(base, 0.0)
        np.testing.assert_allclose(zero.curve.points, base.curve.points, atol=1e-9)
        self.assertLess(zero.evaluation.max_spacing_error, 1e-4)
        self.assertEqual(zero.evaluation.max_abs_delta_t, 0.0)

    def test_stage2_imagic_parallel_invariants(self) -> None:
        # 参考値: I.MAGIC 大半径 835 mm, 複線間隔 34 mm (内線 801 / 外線 869 / 複々線 903)
        base = transition_curve(835.0, 15.0)
        for offset, expected_r in ((-34.0, 801.0), (34.0, 869.0), (68.0, 903.0)):
            with self.subTest(offset=offset):
                res = offset_transition_curve(base, offset)
                self.assertEqual(res.target_radius, expected_r)
                # スクリーン左手系: D > 0 で外側(-y)、D < 0 で内側(+y)
                self.assertAlmostEqual(float(res.origin[0]), 0.0, places=12)
                self.assertAlmostEqual(float(res.origin[1]), -offset, places=12)
                # 相対制御点の y=0（始端曲率 0 厳密条件）
                np.testing.assert_allclose(res.relative_points[0], [0.0, 0.0], atol=1e-12)
                self.assertAlmostEqual(float(res.relative_points[1, 1]), 0.0, places=12)
                self.assertAlmostEqual(float(res.relative_points[2, 1]), 0.0, places=12)
                # 曲率と間隔精度
                self.assertAlmostEqual(res.evaluation.kappa_start, 0.0, places=10)
                self.assertAlmostEqual(res.evaluation.kappa_end, 1.0 / expected_r, places=10)
                self.assertAlmostEqual(res.evaluation.radius_end, expected_r, delta=1e-6)
                self.assertGreaterEqual(res.evaluation.kappa_min, -1e-10)
                self.assertLess(res.evaluation.max_spacing_error, 0.005)
                self.assertEqual(res.evaluation.warnings, ())

    def test_stage2_invalid_inputs_and_cusp(self) -> None:
        base = transition_curve(495.0, 15.0)
        with self.assertRaises(ValueError):
            offset_transition_curve(base, -495.0)
        with self.assertRaises(ValueError):
            offset_transition_curve(base, -600.0)
        with self.assertRaises(ValueError):
            offset_transition_curve(base, 34.0, n_eval=1)
        with self.assertRaises(ValueError):
            offset_transition_curve(base, 34.0, n_ref_dense=5)

    def test_curve_set_and_json(self) -> None:
        empty_set = transition_curve_set(495.0, 15.0)
        self.assertEqual(empty_set.offsets, ())

        curve_set = transition_curve_set(835.0, 15.0, offsets=[-34.0, 34.0, 68.0])
        self.assertEqual(len(curve_set.offsets), 3)
        outer = curve_set.get_offset(34.0)
        self.assertEqual(outer.target_radius, 869.0)
        with self.assertRaises(KeyError):
            curve_set.get_offset(100.0)

        loaded = json.loads(json.dumps(curve_set.to_dict()))
        self.assertEqual(loaded["base"]["radius"], 835.0)
        self.assertEqual(len(loaded["offsets"]), 3)
        self.assertEqual(loaded["offsets"][0]["target_radius"], 801.0)


if __name__ == "__main__":
    unittest.main()
