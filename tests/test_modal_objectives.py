import math
import unittest
from importlib.util import find_spec

from tinker_workflows.training.backend import Rollout, TrainingExample
from tinker_workflows.training.supervised_loss import SupervisedExample


@unittest.skipUnless(find_spec("torch"), "requires worker dependencies")
class ObjectiveTests(unittest.TestCase):
    def test_gradients(self):
        import torch
        from tinker_workflows.training.modal.objectives import policy_loss

        sample = Rollout([2, 3], [-4., -4.], "length")
        example = TrainingExample([1], sample, [1., -1.])
        shift = math.log(8)
        for loss, expected in [
            ("importance_sampling", [-8., 0.125]), ("ppo", [0., 0.]),
            ("cispo", [-4., 0.125]), ("gspo", [-1., 1.]),
            ("dro", [-1 + 0.05 * shift, 1 - 0.05 * shift]),
        ]:
            with self.subTest(loss=loss):
                scores = torch.tensor([-4 + shift, -4 - shift], requires_grad=True)
                policy_loss(loss, scores, example).backward()
                torch.testing.assert_close(scores.grad, torch.tensor(expected))
        with self.assertRaises(ValueError):
            policy_loss("stable_reinforce", scores, example)
        with self.assertRaises(ValueError):
            policy_loss("ppo", scores[:1], example)

    def test_supervised_weights(self):
        import torch
        from tinker_workflows.training.modal.objectives import cross_entropy

        example = SupervisedExample((1,), (2, 3), (0., 0.5))
        self.assertEqual(cross_entropy(torch.tensor([-8., -2.]), example).item(), 1)
