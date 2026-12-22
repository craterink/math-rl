from unittest import TestCase

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.experiments.task_difficulty.compute_matching.calibration import interpolate_size
from tinker_workflows.evaluation.experiments.task_difficulty.composition.calibration import allocate_sizes
from tinker_workflows.evaluation.experiments.task_difficulty.composition.problems import compose, gsm8k_panels


class ComputeMatchingTests(TestCase):
    def test_size_interpolation_and_allocation(self):
        self.assertEqual(interpolate_size(600, {4: 500., 5: 700.}), 4.5)
        self.assertEqual(sorted(allocate_sizes(4.5, 12, 94, mix_sizes=True)), [4] * 6 + [5] * 6)
        self.assertEqual(interpolate_size(500, {4: 500., 5: 700.}), 4)
        with self.assertRaises(ValueError):
            interpolate_size(900, {4: 500., 5: 700.})

    def test_nonmonotone_pilot_lengths(self):
        self.assertEqual(interpolate_size(500, {2: 100., 3: 500., 4: 300., 5: 600.}), 4.5)

    def test_decimal_composition_and_source_identity(self):
        rows = [FreeResponseProblem(eval_index=i, question=f"Question {i}?", gold_answer=gold)
                for i, gold in ((1, "3.5"), (2, "10"))]
        result = compose(rows, "gsm8k")
        self.assertEqual(result.gold_answer, "13.5")
        self.assertEqual(result.extra_fields["component_ids"], [1, 2])
        self.assertEqual(compose(rows[:1], "gsm8k"), rows[0])
        with self.assertRaises(ValueError):
            compose([rows[0], rows[0]], "gsm8k")

    def test_disjoint_gsm_panels(self):
        sources = {i: FreeResponseProblem(eval_index=i, question="Question?", gold_answer="1") for i in range(100)}
        pilot, study = gsm8k_panels(sources, width=12, pilot_count=8, study_count=12, seed=94)
        self.assertFalse(set(sum(pilot, [])) & set(sum(study, [])))
        self.assertTrue(all(len(set(group)) == 12 for group in pilot + study))
