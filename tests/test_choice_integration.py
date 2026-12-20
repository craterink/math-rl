import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tinker_workflows.data.benchmarks import benchmark_question_formatter, load_jsonl
from tinker_workflows.data.problem import FreeResponseProblem, MCProblem
from tinker_workflows.evaluation.question_formatting import FreeResponseQuestionFormatter, MultipleChoiceQuestionFormatter, configure_question_formatter


class ChoiceIntegrationTests(unittest.TestCase):
    def test_canonical_jsonl_and_explicit_formatter(self):
        row = MCProblem(eval_index=0, question="Q", choices=["x", "y"], correct_choice_index=1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "problems.jsonl"
            path.write_text(json.dumps(row.to_dict()))
            self.assertEqual(load_jsonl(path), [row])
            for invalid in (dict(row.to_dict(), correct_choice_index=True), dict(row.to_dict(), correct_choice_index=2),
                            dict(row.to_dict(), choice_labels="AB"), dict(row.to_dict(), gold_answer="B")):
                path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    load_jsonl(path)
        self.assertIs(type(benchmark_question_formatter("gsm8k")), FreeResponseQuestionFormatter)
        self.assertIs(type(benchmark_question_formatter(None)), FreeResponseQuestionFormatter)
        formatter = configure_question_formatter(benchmark_question_formatter(None), "multiple-choice", "12")
        self.assertIsInstance(formatter, MultipleChoiceQuestionFormatter)
        self.assertEqual(formatter.parse_answer(row, "2"), {"kind": "multiple_choice", "index": 1})
        self.assertIsNone(formatter.parse_answer(row, "B"))

    def test_mixed_problem_types_are_rejected(self):
        free = FreeResponseProblem(eval_index=0, question="Q", gold_answer="1")
        mc = MCProblem(eval_index=1, question="Q", choices=["x", "y"], correct_choice_index=0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.jsonl"
            path.write_text("\n".join(json.dumps(row.to_dict()) for row in (free, mc)))
            with self.assertRaisesRegex(ValueError, "single problem type"):
                load_jsonl(path)

    def test_choice_label_override_requires_multiple_choice(self):
        with self.assertRaisesRegex(ValueError, "requires a multiple-choice"):
            configure_question_formatter(benchmark_question_formatter("gsm8k"), choice_labels="12")
