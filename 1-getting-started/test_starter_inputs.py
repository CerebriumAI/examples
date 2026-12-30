import unittest
from pathlib import Path
from runpy import run_path

from pydantic import ValidationError


class StarterInputTests(unittest.TestCase):
    def test_optional_parameter(self):
        for example in ("1-first-cortex-deployment", "3-cpu-only"):
            predict = run_path(Path(__file__).parent / example / "main.py")["predict"]
            with self.subTest(example=example):
                expected = {"your_prompt": "hello", "your_other_return": "success"}
                self.assertEqual(predict(prompt="hello"), expected)
                for value in (None, "world"):
                    self.assertEqual(
                        predict(prompt="hello", your_optional_param=value), expected
                    )
                with self.assertRaises(ValidationError):
                    predict(prompt="hello", your_optional_param=["world"])


if __name__ == "__main__":
    unittest.main()
