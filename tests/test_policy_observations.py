import unittest
from unittest.mock import Mock

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.evaluation.observations import Rollout, first_correct_token
from tinker_workflows.training.evaluation import PolicyEvaluator


class PolicyObservationTest(unittest.TestCase):
    def test_rollout_metrics(self):
        evaluator = PolicyEvaluator(MessageRenderer(BOXED), Mock(), lambda tokens: "".join(map(chr, tokens)))
        problem = FreeResponseProblem(eval_index=0, question="Q", gold_answer="4")
        prefix = r"\boxed{4}"
        tokens = list(map(ord, prefix + r" then \boxed{5}"))
        rollout = Rollout(tokens, [-0.5] * len(tokens), "stop")

        observation = evaluator.observe(problem, rollout, measurements={
            "first_correct_token": first_correct_token,
            "length": lambda response, _renderer, _decode: response.completion_tokens,
        })
        self.assertIs(observation.rollout, rollout)
        self.assertEqual(observation.response, prefix + r" then \boxed{5}")
        self.assertEqual(observation.completion_tokens, len(tokens))
        self.assertEqual(observation.stop_reason, "stop")
        self.assertFalse(observation.correct)
        self.assertEqual(observation.measurements, {"first_correct_token": len(prefix), "length": len(tokens)})
        self.assertEqual(observation.total_logprob, -0.5 * len(tokens))
        self.assertEqual(evaluator.observe(problem, rollout).measurements, {})

    def test_unavailable_logprob(self):
        evaluator = PolicyEvaluator(MessageRenderer(BOXED), Mock(), lambda tokens: "unfinished")
        problem = FreeResponseProblem(eval_index=0, question="Q", gold_answer="4")
        self.assertIsNone(evaluator.observe(problem, Rollout([1, 2], [-1.0], "length")).total_logprob)
        self.assertIsNone(evaluator.observe(problem, Rollout([1], [float("nan")], "length")).total_logprob)
