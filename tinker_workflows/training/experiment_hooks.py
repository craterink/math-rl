"""Opt-in hooks for math RL experiments."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from statistics import mean
from typing import Literal, TypedDict

from tinker_workflows.evaluation.formatting import Formatter
from tinker_workflows.training.hooks import (
    EvaluationEvent,
    Observer,
    SnapshotEvent,
    TrainingRolloutEvent,
)
from tinker_workflows.training.trainer import RolloutGroup

Decode = Callable[[list[int]], str]
TokenPositions = Callable[[list[int]], Iterable[int]]
Phase = Literal["training", "evaluation"]


def between_markers(start: int, stops: frozenset[int]) -> TokenPositions:
    """Locate content tokens in channels delimited by these token IDs."""
    def positions(tokens: list[int]) -> Iterable[int]:
        inside = False
        for index, token in enumerate(tokens):
            if token == start:
                inside = True
            elif token in stops:
                inside = False
            elif inside:
                yield index

    return positions


class BudgetRow(TypedDict):
    phase: Phase
    step: int
    problem: int
    budget: int
    completion: int
    tokens: int
    reasoning_tokens: int | None
    observed: bool
    correct: bool | None
    capped: bool
    first_correct_token: int | None
    squared_advantage: float | None


class TraceRow(TypedDict):
    phase: Phase
    step: int
    problem: int
    completion: int
    visible: str
    tokens: int
    reasoning_tokens: int | None
    capped: bool


class BudgetReplay:
    """Grade identical traces at several cutoffs in training or evaluation."""

    def __init__(
        self,
        formatter: Formatter,
        decode: Decode,
        budgets: tuple[int, ...],
        sink: Callable[[BudgetRow], None],
        reasoning: TokenPositions | None = None,
        trace_sink: Callable[[TraceRow], None] | None = None,
    ) -> None:
        if not budgets or min(budgets) < 1:
            raise ValueError("Supply at least one positive replay budget.")
        self.formatter = formatter
        self.decode = decode
        self.budgets = budgets
        self.sink = sink
        self.reasoning = reasoning
        self.trace_sink = trace_sink

    def _reasoning_count(self, tokens: list[int]) -> int | None:
        return sum(1 for _ in self.reasoning(tokens)) if self.reasoning else None

    def _record(self, phase: Phase, step: int, group: RolloutGroup) -> None:
        problem = group.problem["eval_index"]
        gold = group.problem["gold_answer"]
        if self.trace_sink is not None:
            for i, rollout in enumerate(group.completions):
                self.trace_sink(TraceRow(
                    phase=phase,
                    step=step,
                    problem=problem,
                    completion=i,
                    visible=self.decode(rollout.tokens),
                    tokens=len(rollout.tokens),
                    reasoning_tokens=self._reasoning_count(rollout.tokens),
                    capped=rollout.stop_reason == "length",
                ))
        timing = [
            self.formatter.first_correct_token(rollout.tokens, gold, self.decode)
            for rollout in group.completions
        ]
        for budget in self.budgets:
            prefixes = [rollout.tokens[:budget] for rollout in group.completions]
            rewards = [self.formatter.grade(self.decode(tokens), gold)[1] for tokens in prefixes]
            observed = [
                len(rollout.tokens) >= budget or rollout.stop_reason != "length"
                for rollout in group.completions
            ]
            baseline = mean(rewards) if all(observed) else None
            for i, (tokens, rollout, correct, first, available) in enumerate(
                zip(prefixes, group.completions, rewards, timing, observed, strict=True),
            ):
                self.sink(BudgetRow(
                    phase=phase,
                    step=step,
                    problem=problem,
                    budget=budget,
                    completion=i,
                    tokens=len(tokens),
                    reasoning_tokens=self._reasoning_count(tokens),
                    observed=available,
                    correct=correct if available else None,
                    capped=len(rollout.tokens) > budget or rollout.stop_reason == "length",
                    first_correct_token=first if first is not None and first <= budget else None,
                    squared_advantage=(float(correct) - baseline) ** 2 if baseline is not None else None,
                ))

    def training(self, event: TrainingRolloutEvent) -> None:
        self._record("training", event.step, event.group)

    def evaluation(self, event: EvaluationEvent) -> None:
        for group in event.groups:
            self._record("evaluation", event.step, group)


def save_adapters(
    sink: Callable[[int, str], None], *, every: int = 1, prefix: str = "adapter",
) -> Observer[SnapshotEvent]:
    """Save the initial adapter and a sampler checkpoint at a chosen update cadence."""
    if every < 1:
        raise ValueError("The adapter-saving cadence must be positive.")

    async def save(event: SnapshotEvent) -> None:
        if event.optimizer_updates % every == 0:
            path = await event.save_checkpoint(f"{prefix}-{event.optimizer_updates:04d}")
            sink(event.optimizer_updates, path)

    return save
