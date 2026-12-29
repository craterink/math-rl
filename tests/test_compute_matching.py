from unittest import TestCase

from tinker_workflows.evaluation.experiments.task_difficulty.compute_matching.schema import LengthSample

from tinker_workflows.evaluation.experiments.task_difficulty.compute_matching.calibration import interpolate_size, pilot_medians


class ComputeMatchingTests(TestCase):
    def test_size_interpolation(self):
        self.assertEqual(interpolate_size(600, {4: 500., 5: 700.}), 4.5)
        self.assertEqual(interpolate_size(500, {4: 500., 5: 700.}), 4)
        with self.assertRaises(ValueError):
            interpolate_size(900, {4: 500., 5: 700.})

    def test_pilot_needs_two_sizes_with_usable_draws(self):
        samples = [
            LengthSample(group="pilot", eval_index=1, draw=0, extension_size=size,
                         completion_tokens=size * 100, correct=size != 2, capped=size == 3)
            for size in range(1, 5)
        ]
        self.assertEqual(pilot_medians(samples, (1, 2, 3, 4)), {1: 100., 4: 400.})
        with self.assertRaises(ValueError):
            pilot_medians(samples, (1, 2, 3))
