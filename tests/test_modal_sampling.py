import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "requires worker dependencies")
class SamplingTests(unittest.TestCase):
    def test_left_padding_preserves_real_pad_ids(self):
        import torch
        from tinker_workflows.training.modal.sampling import _left_pad

        ids, mask = _left_pad([[7], [0, 2]], 0, torch.device("cpu"))
        self.assertEqual(ids.tolist(), [[0, 7], [0, 2]])
        self.assertEqual(mask.tolist(), [[0, 1], [1, 1]])

    def test_trim_scores_and_tokens_together(self):
        from tinker_workflows.training.modal.sampling import _rollout

        stops = frozenset({2, 3})
        row = _rollout([7, 3, 0], [-1., -2., -3.], stops)
        self.assertEqual((row.tokens, row.logprobs, row.stop_reason), ([7, 3], [-1., -2.], "stop"))
        self.assertEqual(_rollout([7], [-1.], stops).stop_reason, "length")

    def test_record_previous_draw_and_final_draw(self):
        import torch
        from tinker_workflows.training.modal.sampling import _SampleScores

        scores = _SampleScores()
        first = torch.tensor([[0.2, 0.8], [0.4, 0.6]]).log()
        second = torch.tensor([[0.3, 0.7], [0.1, 0.9]]).log()
        self.assertIs(scores(torch.tensor([[0], [1]]), first), first)
        scores(torch.tensor([[0, 1], [1, 0]]), second)
        result = scores.finish(torch.tensor([0, 1]))
        torch.testing.assert_close(torch.tensor(result).exp(), torch.tensor([[0.8, 0.3], [0.4, 0.9]]))

    def test_generation_defaults_and_stop_override(self):
        from transformers import GenerationConfig
        from tinker_workflows.training.backend import SamplingParams
        from tinker_workflows.training.modal.sampling import _generation_config

        model = GenerationConfig(eos_token_id=[1, 2])
        config = _generation_config(model, SamplingParams(8, 1))
        self.assertEqual((config.eos_token_id, config.pad_token_id, config.top_k), ([1, 2], 1, 0))
        greedy = _generation_config(model, SamplingParams(8, 0, (3,)))
        self.assertFalse(greedy.do_sample)
        self.assertEqual(greedy.eos_token_id, [3])

    def test_filter_before_recording(self):
        import torch
        from tinker_workflows.training.backend import SamplingParams
        from tinker_workflows.training.modal.sampling import _processors, _SampleScores

        for params in (SamplingParams(2, 1, top_k=1), SamplingParams(2, 1, top_p=0.5)):
            scores = _SampleScores()
            logits = torch.tensor([[0.1, 0.9]]).log()
            for process in _processors(params, scores):
                logits = process(torch.tensor([[0]]), logits)
            self.assertEqual(scores.finish(torch.tensor([1])), [[0.0]])

    def tiny_model(self):
        from transformers import LlamaConfig, LlamaForCausalLM

        return LlamaForCausalLM(LlamaConfig(
            vocab_size=12, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
            num_attention_heads=2, eos_token_id=None, pad_token_id=0,
        ))

    def test_one_batch_against_unpadded_forward_pass(self):
        import torch
        from tinker_workflows.training.backend import SamplingParams
        from tinker_workflows.training.modal.sampling import TorchSampler

        model = self.tiny_model()
        sampler = TorchSampler(model)
        prompts = [[1], [2, 3]]
        rows = sampler._draw_batch(prompts, SamplingParams(3, 0.6))
        for prompt, row in zip(prompts, rows, strict=True):
            self.assertEqual(len(row.tokens), 3)
            logits = model(torch.tensor([prompt + row.tokens])).logits[0, len(prompt)-1:-1]
            expected = (logits / 0.6).log_softmax(-1)[range(3), row.tokens]
            torch.testing.assert_close(torch.tensor(row.logprobs), expected)
        greedy = sampler._draw_batch(prompts, SamplingParams(3, 0, tuple(range(12))))
        self.assertEqual(greedy[0].stop_reason, "stop")
        self.assertEqual(greedy[0].logprobs, [0.0])

    def test_groups_cross_batch_boundaries(self):
        import torch
        from tinker_workflows.training.backend import SamplingParams
        from tinker_workflows.training.modal.sampling import TorchSampler

        sampler = TorchSampler(self.tiny_model(), sampling_batch_size=3)
        prompts = [[1], [2, 3]]
        params = SamplingParams(3, 0.6, seed=4)
        state = torch.random.get_rng_state()
        groups = sampler.sample(prompts, 2, params)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(groups, sampler.sample(prompts, 2, params))
        self.assertEqual([len(group) for group in groups], [2, 2])
        greedy = SamplingParams(2, 0)
        grouped = sampler.sample(prompts, 2, greedy)
        for prompt, group in zip(prompts, grouped, strict=True):
            single = sampler.sample([prompt], 1, greedy)[0][0]
            self.assertEqual(group, (single, single))
