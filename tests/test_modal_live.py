"""Opt-in sampling test using a billable GPU."""

import os
import unittest

from tinker_workflows.training.backend import SamplingParams
from tinker_workflows.training.modal.backend import ModalManagedBackend


@unittest.skipUnless(os.getenv("MATH_RL_LIVE_MODAL") == "1", "requires explicit live Modal opt-in")
class LiveTests(unittest.IsolatedAsyncioTestCase):
    async def test_sample_base_model(self):
        model = "HuggingFaceTB/SmolLM2-135M"
        managed = ModalManagedBackend.sampling(base_model=model, concurrency=2)
        params = SamplingParams(4, 1, seed=4)
        async with managed.open() as sampler:
            self.assertEqual(sampler.model, model)
            prompts = [[1, 12, 23], [1, 42]]
            groups = await sampler.sample(sampler.policy, prompts, count=2, parameters=params)
            self.assertEqual([len(group) for group in groups], [2, 2])
            for group in groups:
                for rollout in group:
                    self.assertTrue(0 < len(rollout.tokens) <= params.max_tokens)
                    self.assertEqual(len(rollout.logprobs), len(rollout.tokens))
                    self.assertIn(rollout.stop_reason, ("stop", "length"))
