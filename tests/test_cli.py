"""CLI (python -m vrmcurves) の単体テスト。"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import unittest

from vrmcurves.__main__ import main


def _run_main(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class TestCLI(unittest.TestCase):
    def test_circle_text_output(self) -> None:
        code, out, err = _run_main(["circle", "-R", "495", "-a", "45"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("Circular Curve", out)
        self.assertIn("arc_exact=", out)
        for label in ("P0:", "P1:", "P2:", "P3:"):
            self.assertIn(label, out)

    def test_circle_json_output(self) -> None:
        code, out, err = _run_main(["circle", "--radius", "495", "--angle", "30", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        data = json.loads(out)
        self.assertEqual(data["radius"], 495.0)
        self.assertEqual(data["angle"], 30.0)
        self.assertEqual(len(data["curve"]["points"]), 4)

    def test_circle_parallel_text_output(self) -> None:
        code, out, err = _run_main(["circle", "-R", "495", "-a", "45", "-D", "-34", "34"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("Circular Curve (R=495 mm, angle=45 deg)", out)
        self.assertIn("Parallel Offset Circular Curves", out)
        self.assertIn("D = -34 mm  (target R = 461 mm)", out)
        self.assertIn("D = +34 mm  (target R = 529 mm)", out)

    def test_circle_parallel_json_output(self) -> None:
        code, out, err = _run_main(["circle", "-R", "495", "-a", "30", "-D", "-34", "34", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        data = json.loads(out)
        self.assertEqual(data["base"]["radius"], 495.0)
        self.assertEqual(len(data["offsets"]), 2)
        self.assertEqual([o["offset"] for o in data["offsets"]], [-34.0, 34.0])
        self.assertEqual([o["radius"] for o in data["offsets"]], [461.0, 529.0])

    def test_trans_single_text_output(self) -> None:
        code, out, err = _run_main(["trans", "-R", "495", "-a", "15"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("Stage 1: Base Transition Curve", out)
        self.assertIn("[Entry]", out)
        self.assertIn("[Exit]", out)
        for label in ("P0:", "P1:", "P2:", "P3:", "P4:", "P5:", "P6:", "P7:"):
            self.assertIn(label, out)
        self.assertNotIn("Stage 2:", out)

    def test_trans_parallel_text_output(self) -> None:
        code, out, err = _run_main(["trans", "-R", "835", "-a", "15", "-D", "-34", "34", "68"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("Stage 1: Base Transition Curve", out)
        self.assertIn("Stage 2: Parallel Offset Curves", out)
        self.assertIn("D = -34 mm", out)
        self.assertIn("D = +34 mm", out)
        self.assertIn("D = +68 mm", out)
        for label in ("dq0(rel):", "dq1(rel):", "dq2(rel):", "dq3(rel):"):
            self.assertIn(label, out)

    def test_trans_json_output(self) -> None:
        code, out, err = _run_main(["trans", "-R", "835", "-a", "15", "-D", "-34", "34", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        data = json.loads(out)
        self.assertEqual(data["base"]["radius"], 835.0)
        self.assertEqual(data["base"]["angle"], 15.0)
        self.assertEqual(len(data["offsets"]), 2)
        self.assertEqual([o["offset"] for o in data["offsets"]], [-34.0, 34.0])

    def test_invalid_domain_returns_exit_code_1(self) -> None:
        for argv in (
            ["circle", "-R", "-10", "-a", "30"],
            ["circle", "-R", "495", "-a", "180"],
            ["circle", "-R", "34", "-a", "30", "-D", "-34"],
            ["trans", "-R", "495", "-a", "90"],
            ["trans", "-R", "100", "-a", "15", "-D", "-100"],
        ):
            with self.subTest(argv=argv):
                code, out, err = _run_main(argv)
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn("Error:", err)

    def test_missing_required_args_exits_with_2(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                main(["circle", "-R", "495"])
        self.assertEqual(cm.exception.code, 2)

    def test_module_invocation_version(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "vrmcurves", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("vrmcurves", proc.stdout)
