"""Shared console menu used by Lab 02 and later labs, tested without loading GPU frameworks."""

import io
import math
import unittest
from unittest.mock import patch

import numpy as np

from deep_learning_course._menu import choose_task, jsonable, main

TASKS = {"1": ("A", "task01"), "2": ("B", "task02")}


class SharedMenuTests(unittest.TestCase):
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_choices_and_invalid_input(self, output):
        for choice, expected in [("1", "1"), ("3", "all"), ("0", None)]:
            with self.subTest(choice=choice), patch("builtins.input", side_effect=["9", choice]):
                self.assertEqual(choose_task("02", TASKS), expected)
        self.assertIn("Wpisz numer od 0 do 3.", output.getvalue())

    def test_menu_reuses_environment(self):
        environment = {"gpu": "test"}
        with patch("deep_learning_course._menu.choose_task", side_effect=["2", "1", None]), \
                patch("deep_learning_course._menu.run_tasks", return_value=environment) as run:
            main("02", TASKS, "", ["--fast"])
        self.assertEqual([call.args[2] for call in run.call_args_list], ["2", "1"])
        self.assertIsNone(run.call_args_list[0].kwargs["environment"])
        self.assertIs(run.call_args_list[1].kwargs["environment"], environment)
        self.assertTrue(str(run.call_args_list[0].args[3]).endswith("lab02-fast"))

    def test_argument_skips_menu(self):
        with patch("deep_learning_course._menu.choose_task") as menu, \
                patch("deep_learning_course._menu.run_tasks") as run:
            main("03", TASKS, "", ["--task", "all"])
        menu.assert_not_called()
        self.assertEqual(run.call_args.args[2], "all")
        self.assertTrue(str(run.call_args.args[3]).endswith("lab03"))

    def test_jsonable_converts_numpy_and_nonfinite(self):
        converted = jsonable({"a": np.float32(1.5), "b": [math.nan, np.inf], (1, 2): np.arange(2)})
        self.assertEqual(converted, {"a": 1.5, "b": [None, None], "(1, 2)": [0, 1]})


if __name__ == "__main__":
    unittest.main()
