import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tinker_workflows.data.benchmarks import benchmark_question_formatter, load_jsonl
from tinker_workflows.data.problem import FreeResponseProblem, MCProblem
from tinker_workflows.evaluation.question_formatting import FreeResponseQuestionFormatter, MultipleChoiceQuestionFormatter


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
        self.assertIs(type(benchmark_question_formatter(None, problems=[row])), MultipleChoiceQuestionFormatter)
        formatter = benchmark_question_formatter(None, problems=[row], choice_labels="12")
        self.assertEqual(formatter.parse_answer(row, "2"), {"kind": "multiple_choice", "index": 1})
        self.assertIsNone(formatter.parse_answer(row, "B"))

    def test_mixed_problem_types_are_rejected(self):
        free = FreeResponseProblem(eval_index=0, question="Q", gold_answer="1")
        mc = MCProblem(eval_index=1, question="Q", choices=["x", "y"], correct_choice_index=0)
        with self.assertRaisesRegex(ValueError, "single problem type"):
            benchmark_question_formatter(None, problems=[free, mc])
