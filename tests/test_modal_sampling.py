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
