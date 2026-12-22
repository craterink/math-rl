import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from tinker_workflows.experiments.rollouts import Rollout, RolloutCache, SamplingParams


class CacheTest(unittest.IsolatedAsyncioTestCase):
    async def test_replay_requires_exact_request(self):
        with tempfile.TemporaryDirectory() as root:
            cache = RolloutCache(Path(root) / "rollouts.sqlite3", "a")
            sampler = AsyncMock()
            draw = Rollout([2], [-0.5], "stop")
            sampler.sample_one.return_value = draw
            params = SamplingParams(128, 1., (3,), 94)
            await cache.sample(sampler, [1], params)
            self.assertEqual(await cache.sample(None, [1], params), draw)
            for model, prompt, settings in [
                ("b", [1], params), ("a", [2], params),
                ("a", [1], SamplingParams(128, 1., (3,), 95)),
                ("a", [1], SamplingParams(128, 1., (3,), 94, top_p=.9)),
                ("a", [1], SamplingParams(128, 1., (3,), 94, top_k=10)),
            ]:
                with self.assertRaises(FileNotFoundError):
                    await RolloutCache(Path(root) / "rollouts.sqlite3", model).sample(None, prompt, settings)
            with self.assertRaises(ValueError):
                await cache.sample(sampler, [1], SamplingParams(128, 1.))
            sampler.sample_one.assert_awaited_once()
