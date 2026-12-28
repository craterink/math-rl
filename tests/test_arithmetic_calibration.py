from unittest import TestCase

from tinker_workflows.evaluation.experiments.task_difficulty.arithmetic_extension.calibration import interpolate_operations
from tinker_workflows.evaluation.experiments.task_difficulty.compute_matching.calibration import select_panel
from tinker_workflows.evaluation.experiments.task_difficulty.compute_matching.schema import LengthSample


class ArithmeticCalibrationTests(TestCase):
    def test_select_panel_samples_length_bands(self):
        samples = [
            LengthSample(
                group="L5", eval_index=index, draw=draw, extension_size=0,
                completion_tokens=length, correct=True, capped=False,
            )
            for index, length in [(40, 400), (10, 100), (30, 300), (20, 200)]
            for draw in range(2)
        ]
        samples.append(samples[0].model_copy(update={"eval_index": 50, "draw": 1, "completion_tokens": 50, "capped": True}))
        samples.append(samples[0].model_copy(update={"eval_index": 50, "completion_tokens": 50}))

        self.assertEqual(select_panel(samples, "L5", size=2), ([20, 40], 300.0))

    def test_interpolate_operations_between_pilot_lengths(self):
        self.assertEqual(interpolate_operations(550.0, {40: 700.0, 20: 500.0}), 25)
