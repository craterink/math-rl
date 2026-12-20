"""Question-weighted pass@k for equally sized groups of attempts."""
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import comb, isfinite
from statistics import fmean, mean
from typing import Protocol

from tinker_workflows.evaluation.observations import ResponseObservation


def pass_at_k(correct_counts, n, k):
    if not 1 <= k <= n:
        raise ValueError("Expected 1 <= k <= n")
    return mean(1 - comb(n - c, k) / comb(n, k) for c in correct_counts)


@dataclass(frozen=True)
class MetricSummary:
    mean: float | None
    count: int


class EvaluationMetric(Protocol):
    @property
    def name(self) -> str: ...

    def measure(self, observation: ResponseObservation, /) -> float | None:
        """Return a scalar or None when the observation lacks required data."""
        ...


def summarize_metrics(
    observations: Iterable[ResponseObservation], metrics: Sequence[EvaluationMetric],
) -> dict[str, MetricSummary]:
    """Aggregate available measurements over individual sampled responses."""
    names = [metric.name for metric in metrics]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Metric names must be nonempty and unique.")
    values: dict[str, list[float]] = {name: [] for name in names}
    for observation in observations:
        for metric in metrics:
            value = metric.measure(observation)
            if value is not None:
                if not isfinite(value):
                    raise ValueError(f"Metric {metric.name} produced a nonfinite value.")
                values[metric.name].append(value)
    return {name: MetricSummary(fmean(scores) if scores else None, len(scores))
            for name, scores in values.items()}


class Accuracy:
    name = "accuracy"

    def measure(self, observation: ResponseObservation) -> float:
        return float(observation.correct)


class CompletionLength:
    name = "completion_tokens"

    def measure(self, observation: ResponseObservation) -> float:
        return float(observation.completion_tokens)


class ReasoningLength:
    name = "reasoning_tokens"

    def measure(self, observation: ResponseObservation) -> float | None:
        return observation.reasoning_tokens


class TruncationRate:
    name = "truncation_rate"

    def measure(self, observation: ResponseObservation) -> float:
        return float(observation.stop_reason == "length")


@dataclass(frozen=True)
class PredicateMetric:
    name: str
    predicate: Callable[[ResponseObservation], bool]

    def measure(self, observation: ResponseObservation) -> float:
        return float(self.predicate(observation))


BUILTIN_METRICS: dict[str, EvaluationMetric] = {
    metric.name: metric for metric in (Accuracy(), CompletionLength(), ReasoningLength(), TruncationRate())
}
