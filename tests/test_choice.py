import unittest

from tinker_workflows.evaluation.formatting import ANSWER_FORMATTERS, MultipleChoiceAnswerFormatter


class ChoiceTests(unittest.TestCase):
    def test_final_label(self):
        fmt = MultipleChoiceAnswerFormatter("ABCD")
        self.assertEqual(fmt.grade("A or C?\nC\n", "C"), ("C", True))
        self.assertEqual(fmt.grade("D", "C"), ("D", False))
        for text in ("", "C.", "(C)", "Answer: C", "C D", "E"):
            self.assertEqual(fmt.grade(text, "C"), (None, False))

    def test_numbered(self):
        self.assertEqual(ANSWER_FORMATTERS["numbered-choice"].grade("2", "2"), ("2", True))


class StructuredTests(unittest.TestCase):
    def test_relabel_and_permute(self):
        from tinker_workflows.data.few_shot import few_shot_from_problems
        from tinker_workflows.data.problem import Problem, permute_choices
        from tinker_workflows.evaluation.rendering import MessageRenderer
        from tinker_workflows.evaluation.question_formatting import MultipleChoiceQuestionFormatter

        row = Problem(eval_index=0, question="Q", choices=["same", "same", "other"],
                      choice_labels="ABC", gold_answer="B")
        moved = permute_choices(row, [1, 2, 0])
        self.assertEqual(moved["gold_answer"], "A")
        self.assertEqual(row["gold_answer"], "B")
        with self.assertRaises(ValueError):
            permute_choices(row, [1, 1, 2])
        renderer = MessageRenderer(ANSWER_FORMATTERS["numbered-choice"], question_formatter=MultipleChoiceQuestionFormatter("1234"))
        self.assertIn("1. same", renderer.render(moved)[0]["content"])
        self.assertEqual(renderer.grade(moved, "1"), ("1", True))
        self.assertEqual(renderer.grade(moved, "3"), ("3", False))
        self.assertEqual(renderer.grade(moved, "4"), (None, False))
        self.assertEqual(few_shot_from_problems([moved], renderer.answer_formatter, renderer.question_formatter)[1]["content"], "1")
        self.assertEqual(MessageRenderer(ANSWER_FORMATTERS["choice"]).grade(row, "G"), (None, False))

    def test_independent_question_and_answer_formats(self):
        from tinker_workflows.data.problem import Problem
        from tinker_workflows.evaluation.formatting import BOXED
        from tinker_workflows.evaluation.question_formatting import MultipleChoiceQuestionFormatter
        from tinker_workflows.evaluation.rendering import MessageRenderer

        row = Problem(eval_index=0, question="Q", choices=["one", "two"],
                      choice_labels="AB", gold_answer="B")
        questions = MultipleChoiceQuestionFormatter("12")
        boxed = MessageRenderer(BOXED, question_formatter=questions)
        direct = MessageRenderer(ANSWER_FORMATTERS["choice"], question_formatter=questions)
        self.assertIn("2. two", boxed.render(row)[0]["content"])
        self.assertEqual(boxed.grade(row, r"\boxed{2}"), ("2", True))
        self.assertEqual(direct.grade(row, "2"), ("2", True))
        self.assertEqual(direct.grade(row, "3"), (None, False))
