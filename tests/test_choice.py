import unittest

from tinker_workflows.evaluation.formatting import BOXED, MultipleChoiceAnswerFormatter


class ChoiceTests(unittest.TestCase):
    def test_extract_label(self):
        fmt = MultipleChoiceAnswerFormatter()
        self.assertEqual(fmt.extract_answer("A or C?\nC\n"), "C")
        self.assertEqual(fmt.extract_answer("2"), "2")
        for text in ("", "C.", "(C)", "Answer: C", "C D"):
            self.assertIsNone(fmt.extract_answer(text))

class StructuredTests(unittest.TestCase):
    def test_relabel_and_permute(self):
        from tinker_workflows.data.few_shot import few_shot_from_problems
        from tinker_workflows.data.problem import MCProblem
        from tinker_workflows.evaluation.rendering import MessageRenderer
        from tinker_workflows.evaluation.question_formatting import MultipleChoiceQuestionFormatter

        row = MCProblem(eval_index=0, question="Q", choices=["same", "same", "other"],
                      correct_choice_index=1)
        moved = row.permute_choices([1, 2, 0])
        self.assertEqual(moved.correct_choice_index, 0)
        self.assertEqual(row.correct_choice_index, 1)
        with self.assertRaises(ValueError):
            row.permute_choices([1, 1, 2])
        renderer = MessageRenderer(MultipleChoiceAnswerFormatter(), question_formatter=MultipleChoiceQuestionFormatter("1234"))
        self.assertIn("1. same", renderer.render(moved)[0]["content"])
        self.assertEqual(renderer.grade(moved, "1"), ("1", True))
        self.assertEqual(renderer.grade(moved, "3"), ("3", False))
        self.assertEqual(renderer.grade(moved, "4"), (None, False))
        self.assertEqual(few_shot_from_problems([moved], renderer.answer_formatter, renderer.question_formatter)[1]["content"], "1")
        self.assertEqual(renderer.grade(row, "G"), (None, False))

    def test_independent_question_and_answer_formats(self):
        from tinker_workflows.data.problem import MCProblem
        from tinker_workflows.evaluation.formatting import BOXED
        from tinker_workflows.evaluation.question_formatting import MultipleChoiceQuestionFormatter
        from tinker_workflows.evaluation.rendering import MessageRenderer

        row = MCProblem(eval_index=0, question="Q", choices=["one", "two"],
                      correct_choice_index=1)
        questions = MultipleChoiceQuestionFormatter("12")
        boxed = MessageRenderer(BOXED, question_formatter=questions)
        direct = MessageRenderer(MultipleChoiceAnswerFormatter(), question_formatter=questions)
        self.assertIn("2. two", boxed.render(row)[0]["content"])
        self.assertEqual(boxed.grade(row, r"\boxed{2}"), ("2", True))
        self.assertEqual(direct.grade(row, "2"), ("2", True))
        self.assertEqual(direct.grade(row, "3"), (None, False))

    def test_formatter_layout(self):
        from tinker_workflows.evaluation.question_formatting import MultipleChoiceQuestionFormatter

        from tinker_workflows.data.problem import MCProblem
        problem = MCProblem(eval_index=0, question="Q", choices=["x", "y"], correct_choice_index=1)
        formatter = MultipleChoiceQuestionFormatter("12", separator="\nOptions:\n",
                                                    option_template="({label}) {choice}")
        formatted = formatter.format_question(problem)
        self.assertEqual(formatted.text, "Q\nOptions:\n(1) x\n(2) y")
        self.assertEqual(formatted.expected_answer, "2")
        self.assertEqual(formatted.valid_labels, "12")

    def test_default_question_formatter(self):
        from tinker_workflows.data.problem import FreeResponseProblem, MCProblem
        from tinker_workflows.evaluation.question_formatting import FreeResponseQuestionFormatter, QuestionFormatter
        from tinker_workflows.evaluation.rendering import MessageRenderer

        row = MCProblem(eval_index=0, question="Q", choices=["a", "b"], correct_choice_index=1)
        renderer = MessageRenderer(BOXED)
        self.assertIs(type(renderer.question_formatter), FreeResponseQuestionFormatter)
        with self.assertRaises(TypeError):
            QuestionFormatter()
        with self.assertRaises(ValueError):
            renderer.render(row)
        self.assertEqual(FreeResponseQuestionFormatter().parse_answer(FreeResponseProblem(question="Q", eval_index=0, gold_answer="1"), "1"),
                         {"kind": "free_response", "text": "1"})

    def test_formatter_problem_types(self):
        from tinker_workflows.data.problem import FreeResponseProblem, MCProblem
        from tinker_workflows.evaluation.question_formatting import FreeResponseQuestionFormatter, MultipleChoiceQuestionFormatter

        free = FreeResponseProblem(eval_index=0, question="Q", gold_answer="1")
        mc = MCProblem(eval_index=1, question="Q", choices=["x", "y"], correct_choice_index=0)
        for formatter, wrong_problem in ((FreeResponseQuestionFormatter(), mc), (MultipleChoiceQuestionFormatter(), free)):
            with self.assertRaises(ValueError):
                formatter.format_question(wrong_problem)
            with self.assertRaises(ValueError):
                formatter.parse_answer(wrong_problem, "A")
