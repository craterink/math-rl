import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("modal") and find_spec("peft"), "requires Modal and worker dependencies")
class WorkerTests(unittest.TestCase):
    def test_local_lifecycle(self):
        from tinker_workflows.training.configs import ModalLoRABackendConfig
        from tinker_workflows.training.modal.worker import PolicyWorker

        worker = PolicyWorker(run_id="test")
        with self.assertRaisesRegex(RuntimeError, "lost"):
            worker.finish.local(0, True)
        from tinker_workflows.training.modal.adapter import TorchAdapter
        adapter = Mock(spec=TorchAdapter)
        with patch("transformers.AutoModelForCausalLM.from_pretrained"), patch.object(
            TorchAdapter, "__new__", return_value=adapter
        ):
            worker.initialize.local(ModalLoRABackendConfig("tiny", 2), 1)
            worker.backward.local(0, Mock())
            with self.assertRaisesRegex(RuntimeError, "pending"):
                worker.backward.local(0, Mock())
            self.assertEqual(worker.finish.local(0, False), 0)
            adapter.finish.assert_called_once_with(False)
            worker.backward.local(0, Mock())
            self.assertEqual(worker.finish.local(0, True), 1)
            with self.assertRaisesRegex(ValueError, "Stale"):
                worker.backward.local(0, Mock())
