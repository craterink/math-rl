import unittest
from importlib.util import find_spec
from unittest.mock import patch

from tinker_workflows.training.backend import SamplingParams


@unittest.skipUnless(find_spec("modal") and find_spec("torch"), "requires Modal and Torch")
class WorkerTests(unittest.TestCase):
    @patch("tinker_workflows.training.modal.sampling.TorchSampler")
    @patch("transformers.AutoModelForCausalLM.from_pretrained")
    def test_base_model(self, load, sampler):
        from tinker_workflows.training.modal.worker import SamplingWorker

        worker = SamplingWorker(source="tiny", batch_size=4)
        params = SamplingParams(3, 1)
        self.assertEqual(worker.model_id.local(), "tiny")
        worker.sample.local([[1]], 2, params)
        sampler.assert_called_once_with(load.return_value, 4)
        sampler.return_value.sample.assert_called_once_with([[1]], 2, params)

    @patch("tinker_workflows.training.modal.sampling.TorchSampler")
    @patch("tinker_workflows.training.modal.checkpoints.Checkpoint.load")
    def test_checkpoint_tokenizer(self, load, sampler):
        from tinker_workflows.training.modal.worker import SamplingWorker

        load.return_value.peft_config["default"].base_model_name_or_path = "tiny"
        worker = SamplingWorker(source="modal://math-rl-adapters/run/best", batch_size=2)
        self.assertEqual(worker.model_id.local(), "tiny")
        sampler.assert_called_once_with(load.return_value.to.return_value, 2)
