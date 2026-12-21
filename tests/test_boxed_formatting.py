import unittest

from tinker_workflows.evaluation.formatting import BOXED, InstantBoxedAnswerFormatter


class BoxedFormattingTest(unittest.TestCase):
    def test_escaped_braces_are_part_of_answer(self):
        self.assertEqual(BOXED.extract_answer(r"\boxed{\{1,2\}}"), r"\{1,2\}")
        self.assertIsNone(BOXED.extract_answer(r"\boxed{1\}"))
        self.assertEqual(BOXED.extract_answer(r"\boxed{1\\}"), r"1\\")
        self.assertEqual(BOXED.extract_answer(r"\boxed{\frac{1}{2}}"), r"\frac{1}{2}")

    def test_extract_first_answer(self):
        text = r"\boxed{\frac{1}{2}} then \boxed{7}"
        self.assertEqual(BOXED.extract_first_answer(text), r"\frac{1}{2}")
        self.assertEqual(BOXED.extract_answer(text), "7")
        self.assertIsNone(BOXED.extract_first_answer(r"\boxed{4"))


    def test_instant_formatter_grades_first_box(self):
        formatter = InstantBoxedAnswerFormatter()
        self.assertEqual(formatter.extract_answer(r"\boxed{3} then \boxed{4}"), "3")
        self.assertIsNone(formatter.extract_answer(r"\boxed{3"))
