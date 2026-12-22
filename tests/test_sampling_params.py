import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from tinker_workflows.training.backend import SamplingParams, TinkerSamplingBackend


class SamplingParamsTests(unittest.IsolatedAsyncioTestCase):
    async def test_tinker_filters(self):
        client = AsyncMock()
        client.sample.return_value = SimpleNamespace(sequences=[])
        sampler = TinkerSamplingBackend(client, asyncio.Semaphore(1))

        for params, expected in [
            (SamplingParams(8, 1), (1.0, -1)),
            (SamplingParams(8, 1, top_p=0.9, top_k=12), (0.9, 12)),
        ]:
            await sampler.sample(sampler.policy, [[1]], count=1, parameters=params)
            sent = client.sample.await_args.kwargs["sampling_params"]
            self.assertEqual((sent.top_p, sent.top_k), expected)
