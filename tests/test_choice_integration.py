import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tinker_workflows.data.benchmarks import benchmark_question_formatter, load_jsonl
from tinker_workflows.data.problem import MCProblem
from tinker_workflows.evaluation.question_formatting import QuestionFormatter, MultipleChoiceQuestionFormatter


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
        self.assertIs(type(benchmark_question_formatter("gsm8k")), QuestionFormatter)
        self.assertIs(type(benchmark_question_formatter(None)), QuestionFormatter)
        self.assertIs(type(benchmark_question_formatter(None, problems=[row])), MultipleChoiceQuestionFormatter)
        question = benchmark_question_formatter(None, problems=[row], choice_labels="12").format_question(row)
        self.assertEqual(question.parse_answer("2"), {"kind": "multiple_choice", "index": 1})
        self.assertIsNone(question.parse_answer("B"))
