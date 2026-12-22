import unittest
from unittest.mock import AsyncMock

from tinker_workflows.evaluation.experiments.task_difficulty.perturbations.trajectory import ThinkingPrefix, continue_thinking
from tinker_workflows.training.backend import Rollout


class TrajectoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_insertion_does_not_spend_budget(self):
        cache = AsyncMock()
        cache.sample.return_value = Rollout([4, 5, 9], [-1., -1., -1.], "stop")
        prefix = ThinkingPrefix((1, 2), 2)
        result = await continue_thinking(cache, None, [7], prefix, 5, (9,), 1, insert=(3,))
        self.assertEqual(result, ThinkingPrefix((1, 2, 3, 4, 5), 4, True))
        self.assertEqual(cache.sample.call_args.args[1], [7, 1, 2, 3])
        self.assertEqual(cache.sample.call_args.args[2].max_tokens, 3)
        self.assertEqual(await continue_thinking(cache, None, [7], result, 10, (9,), 2), result)
        cache.sample.assert_awaited_once()
