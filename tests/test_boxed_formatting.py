import unittest

from tinker_workflows.evaluation.formatting import BOXED


class BoxedFormattingTest(unittest.TestCase):
    def test_escaped_braces_are_part_of_answer(self):
        self.assertEqual(BOXED.extract_answer(r"\boxed{\{1,2\}}"), r"\{1,2\}")
        self.assertIsNone(BOXED.extract_answer(r"\boxed{1\}"))
        self.assertEqual(BOXED.extract_answer(r"\boxed{1\\}"), r"1\\")
        self.assertEqual(BOXED.extract_answer(r"\boxed{\frac{1}{2}}"), r"\frac{1}{2}")
