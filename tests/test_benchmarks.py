import unittest
from unittest.mock import patch

from tinker_workflows.data.benchmarks import BENCHMARKS, load_benchmark


class MathTests(unittest.TestCase):
    @patch("datasets.load_dataset")
    def test_registry(self, load):
        load.return_value = [dict(problem="Q", answer="3", unique_id="x", level=2, subject="Algebra")]
        spec = BENCHMARKS["math500"]
        self.assertEqual(spec.load(level=2, subjects=["Algebra"])[0].get("gold_answer"), "3")
        self.assertEqual(load.call_args.kwargs["split"], "test")
        self.assertEqual(spec.load(level=1), [])
        self.assertEqual(BENCHMARKS["biology"].answer_format, "choice")

    def test_level_filter(self):
        with self.assertRaises(ValueError):
            load_benchmark("amc", level=1)

    @patch("datasets.load_dataset")
    def test_math_sources(self, load):
        load.return_value = [dict(question="Q", answer="work #### 7")]
        self.assertEqual(load_benchmark("gsm8k_platinum")[0].get("gold_answer"), "7")
        load.return_value = [dict(problem="Q", url="source", answer=42.0)]
        self.assertEqual(load_benchmark("amc")[0].get("gold_answer"), "42")
        load.return_value = [dict(is_multiple_answer=True), dict(
            is_multiple_answer=False, id=3, question="Q", final_answer=["2"], subfield="Algebra")]
        self.assertEqual(load_benchmark("olympiadbench")[0]["eval_index"], 1)
        load.return_value = [dict(answer=" "), dict(problem="Q", domain=["Geometry"], answer=" x ")]
        self.assertEqual(load_benchmark("omni_math")[0].get("gold_answer"), "x")


class MultiDomainTests(unittest.TestCase):
    @patch("datasets.load_dataset")
    def test_subject_selection(self, load):
        load.return_value = [dict(subject="other", question="P", choices=list("abcd"), answer=0), dict(
            subject="philosophy", question="Q", choices=["one", "two", "three", "four"], answer=1)]
        row, = load_benchmark("mmlu", "dev", subjects=["philosophy"])
        self.assertEqual(row.get("source_id"), "mmlu/dev/1")
        self.assertEqual(row.get("correct_choice_index"), 1)
        self.assertEqual(row.get("choices"), ["one", "two", "three", "four"])
        with self.assertRaises(ValueError):
            load_benchmark("mmlu", subjects=["unknown"])


class ReasoningTests(unittest.TestCase):
    @patch("tinker_workflows.data.general_reasoning.read_verified")
    def test_bbh(self, read):
        read.return_value = '{"examples":[{"input":"Q\\nOptions:\\n(A) first\\n(B) last","target":"(B)"}]}'
        row, = load_benchmark("bbh_logical_deduction_seven_objects")
        self.assertEqual(row.get("correct_choice_index"), 1)
        self.assertEqual(row["question"], "Q")
        with self.assertRaises(ValueError):
            load_benchmark("bbh_date_understanding", "train")


class ScienceTests(unittest.TestCase):
    @patch("tinker_workflows.data.science.read_verified")
    def test_gpqa_permutation(self, read):
        read.return_value = (
            "Question,Correct Answer,Incorrect Answer 1,Incorrect Answer 2,Incorrect Answer 3\n"
            "Q,yes,x,y,z\n"
        )
        row, = load_benchmark("gpqa_diamond")
        self.assertEqual(row.get("choices", [])[row.get("correct_choice_index", -1)], "yes")
        self.assertEqual([row], load_benchmark("gpqa_diamond"))

    def test_biology_pairs(self):
        rows = load_benchmark("biology")
        self.assertEqual(len(rows), 64)
        for i in range(0, 64, 4):
            group = rows[i:i+4]
            self.assertEqual(len({row.get("group_id") for row in group}), 1)
            self.assertEqual(len({row.get("correct_choice_index") for row in group}), 1)
            self.assertEqual({row.get("cohort") for row in group}, {"both", "6", "7", "neither"})
