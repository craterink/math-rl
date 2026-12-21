import unittest
from importlib.util import find_spec

from tinker_workflows.training.backend import SamplingParams, TrainingExample
from tinker_workflows.training.configs import ModalLoRABackendConfig
from tinker_workflows.training.rl_loss import RLUpdate
from tinker_workflows.training.supervised_loss import SupervisedExample, SupervisedUpdate


def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=12, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, eos_token_id=None, pad_token_id=0,
    ))


@unittest.skipUnless(find_spec("peft"), "requires worker dependencies")
class AdapterTests(unittest.TestCase):
    def test_switch_between_sft_and_rl(self):
        import torch
        from tinker_workflows.training.modal.adapter import TorchAdapter

        adapter = TorchAdapter(tiny_model(), ModalLoRABackendConfig("tiny", 2))
        sft = SupervisedUpdate("cross_entropy", [SupervisedExample((1, 2), (3, 4), (0., 1.))])
        before = adapter._logprobs([1, 2], [3, 4]).detach()
        self.assertAlmostEqual(adapter.backward(sft)["loss:sum"], -before[-1].item())
        adapter.finish(False)
        torch.testing.assert_close(adapter._logprobs([1, 2], [3, 4]), before)
        adapter.backward(sft)
        adapter.finish(True)
        self.assertFalse(torch.equal(adapter._logprobs([1, 2], [3, 4]), before))
        rollout = adapter.sample([[1]], 1, SamplingParams(2, 1, seed=2))[0][0]
        rl = RLUpdate("importance_sampling", [TrainingExample([1], rollout, [1., 1.])])
        self.assertAlmostEqual(adapter.backward(rl)["loss:sum"], -2., places=5)
        adapter.finish(True)
        self.assertTrue(all(p.grad is None for p in adapter.model.parameters()))
