import unittest
from dataclasses import dataclass
from collections.abc import Callable

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.metrics import (Accuracy, CompletionLength, MetricSummary, PredicateMetric, ReasoningLength,
                                                TruncationRate, summarize_metrics)
from tinker_workflows.evaluation.observations import ResponseObservation


def observation(correct=True, response="yes", tokens=10, reasoning=None, stop="stop"):
    problem = FreeResponseProblem(eval_index=0, question="Q", gold_answer="1")
    return ResponseObservation(problem, response, None, correct, tokens, stop, reasoning)


@dataclass(frozen=True)
class CallableMetric:
    name: str
    function: Callable[[ResponseObservation], float | None]

    def measure(self, observation: ResponseObservation) -> float | None:
        return self.function(observation)


class MetricTests(unittest.TestCase):
    def test_summary_and_missing(self):
        metric = CallableMetric("thinking", lambda sample: sample.reasoning_tokens)
        self.assertEqual(summarize_metrics([observation(reasoning=3), observation(), observation(reasoning=5)], [metric]),
                         {"thinking": MetricSummary(4, 2)})
        self.assertEqual(summarize_metrics([observation()], [metric]), {"thinking": MetricSummary(None, 0)})

    def test_invalid_metrics(self):
        metric = CallableMetric("test", lambda _: float("nan"))
        with self.assertRaises(ValueError):
            summarize_metrics([observation()], [metric])
        with self.assertRaises(ValueError):
            summarize_metrics([], [metric, metric])

    def test_builtin_metrics(self):
        rows = [observation(response="PASS", tokens=10, stop="length"),
                observation(False, response="B", tokens=20, reasoning=5)]
        metrics = [Accuracy(), CompletionLength(), ReasoningLength(), TruncationRate(),
                   PredicateMetric("refusal", lambda row: row.response.strip() == "PASS")]
        self.assertEqual(summarize_metrics(rows, metrics), {
            "accuracy": MetricSummary(0.5, 2),
            "completion_tokens": MetricSummary(15, 2),
            "reasoning_tokens": MetricSummary(5, 1),
            "truncation_rate": MetricSummary(0.5, 2),
            "refusal": MetricSummary(0.5, 2),
        })
