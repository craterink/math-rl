import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from tinker_workflows.training.modal.checkpoints import Checkpoint


class CheckpointTests(unittest.TestCase):
    def test_paths(self):
        ref = Checkpoint("a", "step-1")
        self.assertEqual(Checkpoint.parse(ref.uri), ref)
        for uri in ("tinker://a/b", ref.uri + "/more", ref.uri + "/..", Checkpoint("a", "b").uri[:-1] + ".."):
            with self.assertRaises(ValueError):
                Checkpoint.parse(uri)

    @unittest.skipUnless(find_spec("peft"), "requires worker dependencies")
    def test_roundtrip(self):
        import torch
        from transformers import AutoModelForCausalLM
        from test_modal_adapter import tiny_model
        from tinker_workflows.training.configs import ModalLoRABackendConfig
        from tinker_workflows.training.modal.adapter import TorchAdapter
        from tinker_workflows.training.supervised_loss import SupervisedExample, SupervisedUpdate

        with TemporaryDirectory() as folder:
            base = Path(folder) / "base"
            tiny_model().save_pretrained(base)
            adapter = TorchAdapter(AutoModelForCausalLM.from_pretrained(base), ModalLoRABackendConfig(str(base), 2))
            adapter.backward(SupervisedUpdate("cross_entropy", [SupervisedExample((1,), (2,), (1.,))]))
            adapter.finish(True)
            ref = Checkpoint("run", "step")
            ref.save(adapter.model, Path(folder))
            with self.assertRaises(FileExistsError):
                ref.save(adapter.model, Path(folder))
            restored = ref.load(Path(folder))
            ids = torch.tensor([[1, 2]])
            torch.testing.assert_close(restored(ids).logits, adapter.model(ids).logits, rtol=0, atol=0)
