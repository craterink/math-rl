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
    def test_open_existing_adapter(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

        with TemporaryDirectory() as folder:
            base = Path(folder) / "base"
            LlamaForCausalLM(LlamaConfig(
                vocab_size=12, hidden_size=8, intermediate_size=16,
                num_hidden_layers=1, num_attention_heads=2,
            )).save_pretrained(base)
            model = get_peft_model(
                AutoModelForCausalLM.from_pretrained(base),
                LoraConfig(r=2, target_modules=["q_proj"], init_lora_weights=False),
            ).eval()
            ref = Checkpoint("run", "step")
            model.save_pretrained(str(Path(folder) / ref.run / ref.name))
            restored = ref.load(Path(folder))
            ids = torch.tensor([[1, 2]])
            torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=0, atol=0)
            self.assertFalse(any(p.requires_grad for p in restored.parameters()))
