import unittest

from tinker_workflows.evaluation.experiments.qwen_difficulty.run import measure


class TextTokens:
    def decode(self, tokens):
        return "".join(tokens)


class QwenTest(unittest.TestCase):
    def test_count_thinking_but_only_grade_visible_box(self):
        tokens = [r"\boxed{4}", "</think>", r"\boxed{", "4}", "done"]
        row = measure(TextTokens(), "4", tokens, [-1] * 5, False, True)
        self.assertTrue(row["correct"])
        self.assertEqual(row["first"], 4)
        self.assertEqual(row["length"], 5)
        capped = measure(TextTokens(), "4", tokens[:1], [-1], True, True)
        self.assertIsNone(capped["first"])
        self.assertFalse(capped["correct"])

    def test_instant_excludes_tokens_after_nested_box(self):
        row = measure(TextTokens(), "1/2", [r"\frac{1}", "{2}", "}", "later"], [-1, -1, -1, -5], False, False)
        self.assertEqual(row["total"], -3)
        self.assertEqual(row["first"], 3)
