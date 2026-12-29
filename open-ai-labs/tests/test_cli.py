"""命令行、公共入口和独立调用示例的接口测试。"""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from ailabs import LABS, run_lab
from ailabs.__main__ import main
from examples.lab_check import choose_threshold, verify_route


class CommandLineTests(unittest.TestCase):
    def capture(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(list(args)), 0)
        return output.getvalue()

    def test_single_result_matches_api(self):
        report = json.loads(self.capture("b04", "--seed", "17", "--json"))
        self.assertEqual(report, {"B04": run_lab("B04", 17)})
        self.assertIn("召回率", self.capture("B04"))

    def test_all_labs_without_prompt(self):
        with patch("builtins.input", side_effect=AssertionError("不应打开交互菜单")):
            full = json.loads(self.capture("--json"))
        self.assertEqual(set(full), {"B01", "B02", "B04", "B05", "B09", "B10", "B13"})
        self.assertEqual(list(full), list(LABS))

    def test_menu_recovers_from_typo(self):
        with patch("builtins.input", side_effect=["00", "b02"]):
            output = self.capture()
        self.assertIn("未找到", output)
        self.assertIn("leaky_relu", output)

    def test_quit_and_end_of_input(self):
        for value in (["q"], EOFError):
            with patch("builtins.input", side_effect=value):
                self.assertNotIn("离线教学演示", self.capture())

    def test_unknown_code_and_negative_seed(self):
        for args in (["B03"], ["B01", "--seed", "-1"]):
            with self.assertRaises(SystemExit) as error, redirect_stderr(io.StringIO()):
                main(args)
            self.assertEqual(error.exception.code, 2)
        with self.assertRaises(ValueError):
            run_lab("B03")
        with self.assertRaises(ValueError):
            run_lab("B01", -1)


class ExampleTests(unittest.TestCase):
    def test_threshold_depends_on_cost(self):
        rows = run_lab("B04")["thresholds"]
        self.assertEqual(choose_threshold(rows, 1, 5), ("0.3", 2))
        self.assertEqual(choose_threshold(rows, 5, 1), ("0.7", 1))
        with self.assertRaises(ValueError):
            choose_threshold(rows, 1, -1)

    def test_route_validation(self):
        report = run_lab("B09")
        self.assertEqual(verify_route(report), 0)
        for path in ([], [[0, 0], [4, 6]], [[0, 0], [-1, 0]], [[0, 0], [0, 1], [0, 2]]):
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify_route({**report, "path_rc": path})


if __name__ == "__main__":
    unittest.main()
