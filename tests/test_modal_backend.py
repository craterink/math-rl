import unittest
from importlib.util import find_spec
from unittest.mock import AsyncMock, Mock, patch

from tinker_workflows.training.backend import PolicyRef, Rollout, SamplingParams
from tinker_workflows.training.modal.backend import ModalManagedBackend, ModalSamplingBackend


class BackendTests(unittest.IsolatedAsyncioTestCase):
    async def test_fixed_sampler(self):
        worker = Mock()
        rollout = Rollout([1], [-1.], "stop")
        worker.sample.remote.aio = AsyncMock(return_value=[(rollout,)])
        sampler = ModalSamplingBackend(worker, "tiny")
        params = SamplingParams(1, 1)
        self.assertEqual(await sampler.sample_one([3], params), rollout)
        with self.assertRaises(ValueError):
            await sampler.sample(PolicyRef(1), [[3]], count=1, parameters=params)
        worker.sample.remote.aio.assert_awaited_once_with([[3]], 1, params)

    def test_validate_before_launch(self):
        for options in ({}, {"base_model": "a", "model_path": "b"}, {"model_path": "tinker://x"},
                        {"base_model": "a", "concurrency": 0}):
            with self.assertRaises(ValueError):
                ModalManagedBackend.sampling(**options)

    @unittest.skipUnless(find_spec("modal"), "requires Modal SDK")
    @patch("tinker_workflows.training.modal.worker.app")
    @patch("tinker_workflows.training.modal.worker.SamplingWorker")
    @patch("modal.Volume.from_name")
    async def test_volume_only_for_checkpoint(self, volume, worker, app):
        instance = worker.with_options.return_value.return_value
        instance.model_id.remote.aio = AsyncMock(return_value="tiny")
        async with ModalManagedBackend.sampling(base_model="tiny").open() as sampler:
            self.assertEqual(sampler.model, "tiny")
            volume.assert_not_called()
        async with ModalManagedBackend.sampling(model_path="modal://math-rl-adapters/run/best").open():
            volume.return_value.with_mount_options.assert_called_once_with(read_only=True)
            self.assertIn("/checkpoints", worker.with_options.call_args.kwargs["volumes"])
        self.assertEqual(app.run.aio.return_value.__aexit__.await_count, 2)
