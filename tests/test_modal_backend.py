import asyncio
import unittest
from unittest.mock import AsyncMock, Mock

from tinker_workflows.training.backend import PolicyRef, Rollout, SamplingParams
from tinker_workflows.training.configs import ModalLoRABackendConfig
from tinker_workflows.training.modal.backend import ModalLoRABackend, ModalManagedBackend, ModalSamplingBackend
from tinker_workflows.training.supervised_loss import SupervisedExample, SupervisedUpdate


class BackendTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.worker = Mock()
        self.worker.backward.remote.aio = AsyncMock(return_value={"loss:sum": 3.})
        self.worker.finish.remote.aio = AsyncMock(return_value=1)
        self.backend = ModalLoRABackend(self.worker, "tiny", "ppo")
        self.request = SupervisedUpdate("cross_entropy", [SupervisedExample((1,), (2,), (0.5,))])

    async def test_hook_before_publish(self):
        async def inspect(loss, metrics):
            self.assertEqual((loss, metrics), (6., {"loss:sum": 3.}))
            self.worker.finish.remote.aio.assert_not_awaited()

        result = await self.backend.update(self.request, after_loss=inspect)
        self.worker.finish.remote.aio.assert_awaited_once_with(0, True)
        self.assertEqual(result.policy, PolicyRef(1))
        self.assertEqual(self.backend.current_policy, result.policy)
        with self.assertRaises(ValueError):
            await self.backend.sample(PolicyRef(0), [[1]], count=1, parameters=SamplingParams(2, 1))

    async def test_cancelled_hook_discards_gradients(self):
        with self.assertRaises(asyncio.CancelledError):
            await self.backend.update(self.request, after_loss=AsyncMock(side_effect=asyncio.CancelledError))
        self.worker.finish.remote.aio.assert_awaited_once_with(0, False)
        self.assertEqual(self.backend.current_policy, PolicyRef(0))

    async def test_fixed_sampler(self):
        rollout = Rollout([1], [-1.], "stop")
        self.worker.sample.remote.aio = AsyncMock(return_value=[(rollout,)])
        sampler = ModalSamplingBackend(self.worker, "tiny")
        self.assertEqual(await sampler.sample_one([3], SamplingParams(1, 1)), rollout)

    def test_managed_checkpoint(self):
        with self.assertRaises(ValueError):
            ModalManagedBackend.sampling()
        managed = ModalManagedBackend.lora(ModalLoRABackendConfig("tiny", 2, concurrency=3), gpu="A100")
        sampler = managed.checkpoint_sampler("modal://math-rl-adapters/run/best")
        self.assertEqual((sampler.concurrency, sampler.gpu), (3, "A100"))
