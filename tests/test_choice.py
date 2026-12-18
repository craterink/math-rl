import unittest

from tinker_workflows.evaluation.formatting import FORMATTERS, MultipleChoiceFormatter


class ChoiceTests(unittest.TestCase):
    def test_final_label(self):
        fmt = MultipleChoiceFormatter("ABCD")
        self.assertEqual(fmt.grade("A or C?\nC\n", "C"), ("C", True))
        self.assertEqual(fmt.grade("D", "C"), ("D", False))
        for text in ("", "C.", "(C)", "Answer: C", "C D", "E"):
            self.assertEqual(fmt.grade(text, "C"), (None, False))

    def test_numbered(self):
        self.assertEqual(FORMATTERS["numbered-choice"].grade("2", "2"), ("2", True))


class StructuredTests(unittest.TestCase):
    def test_relabel_and_permute(self):
        from tinker_workflows.data.few_shot import few_shot_from_problems
        from tinker_workflows.data.problem import Problem, permute_choices
        from tinker_workflows.evaluation.rendering import Renderer

        row = Problem(eval_index=0, question="Q", choices=["same", "same", "other"],
                      choice_labels="ABC", gold_answer="B")
        moved = permute_choices(row, [1, 2, 0])
        self.assertEqual(moved["gold_answer"], "A")
        self.assertEqual(row["gold_answer"], "B")
        with self.assertRaises(ValueError):
            permute_choices(row, [1, 1, 2])
        renderer = Renderer(FORMATTERS["numbered-choice"])
        self.assertIn("1. same", renderer.render(moved)[0]["content"])
        self.assertEqual(renderer.grade(moved, "1"), ("1", True))
        self.assertEqual(renderer.grade(moved, "3"), ("3", False))
        self.assertEqual(renderer.grade(moved, "4"), (None, False))
        self.assertEqual(few_shot_from_problems([moved], renderer.formatter)[1]["content"], "1")
        self.assertEqual(Renderer(FORMATTERS["choice"]).grade(row, "G"), (None, False))
