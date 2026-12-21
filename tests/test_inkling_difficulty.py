import unittest
from unittest.mock import patch

from tinker_workflows.evaluation.experiments.inkling_difficulty import run


class CharacterTokenizer:
    def decode(self, ids, **kwargs):
        return "".join(ids)


class DifficultyTest(unittest.TestCase):
    def test_continuation_preserves_first_box_but_can_change_final_grade(self):
        prefix = r"<|content_thinking|>\boxed{4}<|end_message|><|content_text|>\boxed{3}"
        tokens = list(prefix + r" then \boxed{4} or \boxed{5}")
        with patch.object(run, "BLOCK", len(prefix)):
            row = run.measure(CharacterTokenizer(), "L1", 0, "4", tokens, [-1] * len(tokens), False, True)
        self.assertFalse(row["initial"])
        self.assertFalse(row["correct"])
        self.assertEqual(row["first"], len(prefix + r" then \boxed{4}"))
        self.assertEqual(row["total"], -len(tokens))

    def test_instant_grades_only_first_complete_box(self):
        self.assertTrue(run.instant_correct(r"\frac{1}{2}} then \boxed{7}", "0.5"))
        self.assertFalse(run.instant_correct(r"3} then \boxed{4}", "4"))
        self.assertFalse(run.instant_correct("4", "4"))

    def test_unfinished_thinking(self):
        tokens = list(r"<|content_thinking|>\boxed{4}")
        row = run.measure(CharacterTokenizer(), "L1", 1, "4", tokens, [-1] * len(tokens), True, False)
        self.assertIsNone(row["first"])
        self.assertFalse(row["correct"])
        self.assertTrue(row["cap"])
