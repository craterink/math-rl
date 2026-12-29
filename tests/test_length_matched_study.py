from random import Random
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.experiments.task_difficulty.compute_matching import pilot, run
from tinker_workflows.evaluation.experiments.task_difficulty.compute_matching.calibrate import (
    CalibratedArm, Calibration,
)
from tinker_workflows.evaluation.experiments.task_difficulty.compute_matching.extensions import (
    ArithmeticExtension, MathComposition,
)
from tinker_workflows.evaluation.experiments.task_difficulty.compute_matching.schema import LengthSample


class MatchedStudyTests(IsolatedAsyncioTestCase):
    async def test_study_reuses_pilot_rows_and_shares_the_original_baseline(self):
        sources = {i: FreeResponseProblem(eval_index=i, question=str(i), gold_answer=str(i)) for i in range(500)}
        extensions = {"l1_arithmetic": ArithmeticExtension(sources), "l1_composition": MathComposition(sources)}

        async def measure(config, jobs, *, replay):
            return [LengthSample(group=j.group, eval_index=j.problem.eval_index, extension_size=j.extension_size,
                                 draw=j.draw, completion_tokens=100 * j.extension_size, correct=True, capped=False)
                    for j in jobs]

        arms = {}
        with patch.object(pilot, "sample_lengths", measure):
            for name, extension in extensions.items():
                result = await pilot.run_pilot(extension, name, run.StudyConfig(), 94, Random(94), replay=True)
                self.assertEqual(len(result.samples), 12 * len(extension.pilot_sizes))
                arms[name] = CalibratedArm(pilot=result, k=result.size_for(830))

        reference = run.ReferencePanel(group="L5", ids=[1], target_length=830)
        calibration = Calibration(seed=94, reference=reference, arms=arms, study_seed=42)
        with patch.object(run, "reference_group", return_value=[]):
            groups = run.study_groups(calibration, extensions)
        self.assertEqual(sum(label == "L1" for label, _, _ in groups), 12)
        for name, arm in arms.items():
            self.assertEqual(arm.k, 8)
            self.assertEqual([p for label, _, p in groups if label == name],
                             [extensions[name].extend(row, 8) for row in arm.pilot.rows])
