import unittest
from unittest.mock import patch

from tinker_workflows.data.benchmarks import BENCHMARKS, load_benchmark


class MathTests(unittest.TestCase):
    @patch("datasets.load_dataset")
    def test_registry(self, load):
        load.return_value = [dict(problem="Q", answer="3", unique_id="x", level=2, subject="Algebra")]
        spec = BENCHMARKS["math500"]
        self.assertEqual(spec.load(level=2, subjects=["Algebra"])[0].gold_answer, "3")
        self.assertEqual(load.call_args.kwargs["split"], "test")
        self.assertEqual(spec.load(level=1), [])

    def test_level_filter(self):
        with self.assertRaises(ValueError):
            load_benchmark("amc", level=1)

    @patch("datasets.load_dataset")
    def test_math_sources(self, load):
        load.return_value = [dict(question="Q", answer="work #### 7")]
        self.assertEqual(load_benchmark("gsm8k_platinum")[0].gold_answer, "7")
        load.return_value = [dict(problem="Q", url="source", answer=42.0)]
        self.assertEqual(load_benchmark("amc")[0].gold_answer, "42")
        load.return_value = [dict(is_multiple_answer=True), dict(
            is_multiple_answer=False, id=3, question="Q", final_answer=["2"], subfield="Algebra")]
        self.assertEqual(load_benchmark("olympiadbench")[0].eval_index, 1)
        load.return_value = [dict(answer=" "), dict(problem="Q", domain=["Geometry"], answer=" x ")]
        self.assertEqual(load_benchmark("omni_math")[0].gold_answer, "x")

    @patch("datasets.load_dataset")
    def test_2026_contests(self, load):
        load.return_value = [dict(problem_idx=3, problem="Q", answer=42)]
        row = load_benchmark("aime2026")[0]
        self.assertEqual((row.eval_index, row.question, row.gold_answer), (3, "Q", "42"))
        self.assertEqual(load.call_args.args[0], "MathArena/aime_2026")
        self.assertEqual(load.call_args.kwargs["split"], "train")
        load.return_value = [dict(problem_idx=8, problem="Q", answer=r"\frac{1}{2}", problem_type=["Algebra"])]
        row = load_benchmark("hmmt_feb2026")[0]
        self.assertEqual((row.eval_index, row.gold_answer, row.subject), (8, r"\frac{1}{2}", "Algebra"))
        self.assertEqual(load.call_args.args[0], "MathArena/hmmt_feb_2026")
        self.assertEqual(load.call_args.kwargs["split"], "train")
