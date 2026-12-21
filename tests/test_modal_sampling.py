import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "requires worker dependencies")
class SamplingTests(unittest.TestCase):
    def test_grouping_seed_and_scores(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        from tinker_workflows.training.backend import SamplingParams
        from tinker_workflows.training.modal.sampling import TorchSampler

        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=12, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
            num_attention_heads=2, eos_token_id=None, pad_token_id=0,
        ))
        sampler = TorchSampler(model, sampling_batch_size=3)
        prompts = [[1], [2, 3]]
        params = SamplingParams(3, 0.6, seed=4)
        groups = sampler.sample(prompts, 2, params)
        self.assertEqual(groups, sampler.sample(prompts, 2, params))
        for prompt, group in zip(prompts, groups, strict=True):
            self.assertEqual(len(group), 2)
            for rollout in group:
                self.assertEqual(len(rollout.tokens), 3)
                logits = model(torch.tensor([prompt + rollout.tokens])).logits[0, len(prompt)-1:-1]
                expected = (logits / 0.6).log_softmax(-1)[range(3), rollout.tokens]
                torch.testing.assert_close(torch.tensor(rollout.logprobs), expected)
        greedy = sampler.sample(prompts, 1, SamplingParams(3, 0, tuple(range(12))))
        self.assertEqual(greedy[0][0].stop_reason, "stop")
        self.assertEqual(greedy[0][0].logprobs, [0.0])
        filtered = sampler.sample(prompts, 1, SamplingParams(2, 1, top_k=1))
        self.assertEqual(filtered[0][0].logprobs, [0.0, 0.0])
