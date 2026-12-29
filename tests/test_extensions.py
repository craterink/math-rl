from unittest import TestCase

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.experiments.task_difficulty.compute_matching.extensions import (
    ArithmeticExtension, GSM8KComposition, L1_ANCHORS, MathComposition,
)


class ExtensionTests(TestCase):
    def setUp(self):
        self.sources = {i: FreeResponseProblem(eval_index=i, question=f"Question {i}?", gold_answer=str(i))
                        for i in range(500)}

    def test_math_arms_share_anchors(self):
        for extension in (ArithmeticExtension(self.sources), MathComposition(self.sources)):
            rows = extension.build_panel(94)
            self.assertEqual([row[0] for row in rows], list(L1_ANCHORS))
            self.assertEqual(extension.extend(rows[0], extension.original_size), self.sources[L1_ANCHORS[0]])

    def test_arithmetic_updates_the_prompt_and_answer_together(self):
        extension = ArithmeticExtension(self.sources)
        result = extension.extend([404], 3)
        self.assertIn("add 17; subtract 8; multiply by 2", result.question)
        self.assertEqual(result.gold_answer, str((404 + 17 - 8) * 2))
        with self.assertRaises(ValueError):
            extension.extend([404], -1)

    def test_composition_uses_the_first_k_questions(self):
        extension = MathComposition(self.sources)
        result = extension.extend([2, 7, 11], 2)
        self.assertEqual(result.gold_answer, "9")
        self.assertEqual(result.extra_fields["component_ids"], [2, 7])
        with self.assertRaises(ValueError):
            extension.extend([2, 2], 2)
        with self.assertRaises(ValueError):
            extension.extend([2, 7], 3)

    def test_gsm_panel_is_seeded_and_has_distinct_components(self):
        extension = GSM8KComposition(self.sources)
        rows = extension.build_panel(94)
        self.assertEqual(rows, extension.build_panel(94))
        self.assertEqual(len({row[0] for row in rows}), 12)
        self.assertTrue(all(len(set(row)) == len(row) == 12 for row in rows))
