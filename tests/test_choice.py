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
