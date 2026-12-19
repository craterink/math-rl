import unittest

from tinker_workflows.evaluation.formatting import ANSWER_FORMATTERS, MultipleChoiceAnswerFormatter


class ChoiceTests(unittest.TestCase):
    def test_extract_label(self):
        fmt = MultipleChoiceAnswerFormatter()
        self.assertEqual(fmt.extract_answer("A or C?\nC\n"), "C")
        self.assertEqual(fmt.extract_answer("2"), "2")
        for text in ("", "C.", "(C)", "Answer: C", "C D"):
            self.assertIsNone(fmt.extract_answer(text))

    def test_canonical_grading(self):
        from tinker_workflows.data.problem import FreeResponseProblem, MCProblem, grade_problem

        mc = MCProblem(eval_index=0, question="Q", choices=["same", "same"], correct_choice_index=1)
        self.assertTrue(grade_problem(mc, 1))
        for answer in (0, "B", "1", None, True):
            self.assertFalse(grade_problem(mc, answer))
        free = FreeResponseProblem(eval_index=1, question="Q", gold_answer="1/2")
        self.assertTrue(grade_problem(free, "0.5"))
        self.assertFalse(grade_problem(free, 1))


class StructuredTests(unittest.TestCase):
    def test_relabel_and_permute(self):
        from tinker_workflows.data.few_shot import few_shot_from_problems
        from tinker_workflows.data.problem import MCProblem, permute_choices
        from tinker_workflows.evaluation.rendering import MessageRenderer
        from tinker_workflows.evaluation.question_formatting import MultipleChoiceQuestionFormatter

        row = MCProblem(eval_index=0, question="Q", choices=["same", "same", "other"],
                      correct_choice_index=1)
        moved = permute_choices(row, [1, 2, 0])
        self.assertEqual(moved["correct_choice_index"], 0)
        self.assertEqual(row["correct_choice_index"], 1)
        with self.assertRaises(ValueError):
            permute_choices(row, [1, 1, 2])
        renderer = MessageRenderer(ANSWER_FORMATTERS["choice"], question_formatter=MultipleChoiceQuestionFormatter("1234"))
        self.assertIn("1. same", renderer.render(moved)[0]["content"])
        self.assertEqual(renderer.grade(moved, "1"), ("1", True))
        self.assertEqual(renderer.grade(moved, "3"), ("3", False))
        self.assertEqual(renderer.grade(moved, "4"), (None, False))
        self.assertEqual(few_shot_from_problems([moved], renderer.answer_formatter, renderer.question_formatter)[1]["content"], "1")
        self.assertEqual(MessageRenderer(ANSWER_FORMATTERS["choice"]).grade(row, "G"), (None, False))

    def test_independent_question_and_answer_formats(self):
        from tinker_workflows.data.problem import MCProblem
        from tinker_workflows.evaluation.formatting import BOXED
        from tinker_workflows.evaluation.question_formatting import MultipleChoiceQuestionFormatter
        from tinker_workflows.evaluation.rendering import MessageRenderer

        row = MCProblem(eval_index=0, question="Q", choices=["one", "two"],
                      correct_choice_index=1)
        questions = MultipleChoiceQuestionFormatter("12")
        boxed = MessageRenderer(BOXED, question_formatter=questions)
        direct = MessageRenderer(ANSWER_FORMATTERS["choice"], question_formatter=questions)
        self.assertIn("2. two", boxed.render(row)[0]["content"])
        self.assertEqual(boxed.grade(row, r"\boxed{2}"), ("2", True))
        self.assertEqual(direct.grade(row, "2"), ("2", True))
        self.assertEqual(direct.grade(row, "3"), (None, False))

    def test_canonical_jsonl_and_formatter_layout(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tinker_workflows.data.benchmarks import load_jsonl
        from tinker_workflows.evaluation.question_formatting import MultipleChoiceQuestionFormatter

        row = {"eval_index": 0, "question": "Q", "choices": ["x", "y"], "correct_choice_index": 1}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "problems.jsonl"
            path.write_text(json.dumps(row))
            self.assertEqual(load_jsonl(path), [row])
            for invalid in (dict(row, correct_choice_index=True), dict(row, correct_choice_index=2),
                            dict(row, choice_labels="AB"), dict(row, gold_answer="B")):
                path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    load_jsonl(path)

        from tinker_workflows.data.problem import MCProblem
        problem = MCProblem(eval_index=0, question="Q", choices=["x", "y"], correct_choice_index=1)
        formatter = MultipleChoiceQuestionFormatter("12", separator="\nOptions:\n",
                                                    option_template="({label}) {choice}")
        formatted = formatter.format_question(problem)
        self.assertEqual(formatted.text, "Q\nOptions:\n(1) x\n(2) y")
        self.assertEqual(formatted.expected_answer, "2")
        self.assertEqual(formatted.valid_labels, "12")
