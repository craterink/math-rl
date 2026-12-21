import unittest
from dataclasses import dataclass
from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.observations import ResponseObservation, Rollout
from tinker_workflows.training.rewards import CorrectnessReward, RewardFunction


def observation(correct=True, response="yes", tokens=4):
    problem = FreeResponseProblem(eval_index=0, question="Q", gold_answer="1")
    return ResponseObservation(problem, Rollout([0] * tokens, [-1.0] * tokens, "stop"), response, None, correct)


@dataclass(frozen=True)
class CallableReward(RewardFunction):
    function: Callable[[ResponseObservation], float]

    def _reward(self, observation: ResponseObservation) -> float:
        return self.function(observation)


class RewardTests(unittest.TestCase):
    def test_correctness(self):
        self.assertEqual(CorrectnessReward()(observation()), 1)
        self.assertEqual(CorrectnessReward()(observation(False)), 0)

    def test_finite(self):
        for invalid in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                CallableReward(lambda _: invalid)(observation())

    def test_trainer_uses_reward_instead_of_correctness(self):
        from tinker_workflows.evaluation.formatting import FINAL_LINE
        from tinker_workflows.evaluation.rendering import MessageRenderer
        from tinker_workflows.training.backend import RLBackend
        from tinker_workflows.training.configs import EvalConfig, TrainerConfig
        from tinker_workflows.training.evaluation import RolloutGroup
        from tinker_workflows.training.rl_trainer import SyncRLTrainer
        from transformers import PreTrainedTokenizerBase

        backend = cast(RLBackend, SimpleNamespace(default_rl_loss="importance_sampling"))
        tokenizer = cast(PreTrainedTokenizerBase, SimpleNamespace(eos_token_id=None))
        trainer = SyncRLTrainer(
            backend, TrainerConfig(), EvalConfig(32), MessageRenderer(FINAL_LINE),
            tokenizer, lambda tokens: str(tokens[0]),
            reward=CallableReward(lambda sample: float(sample.response)),
        )
        problem = observation().problem
        rollouts = (Rollout([2], [-1.0], "stop"), Rollout([4], [-1.0], "stop"))
        examples = trainer._training_examples([RolloutGroup(problem, [0], rollouts)])
        self.assertEqual([tuple(row.advantages) for row in examples], [(-1.0,), (1.0,)])
