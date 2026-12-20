"""Train an open policy on explicit assistant targets."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass

from tinker_workflows.data.benchmarks import Problem
from tinker_workflows.evaluation.metrics import EvaluationMetric
from tinker_workflows.evaluation.rendering import Message

from .backend import PolicyRef, SamplingParams, TrainingBackend
from .configs import EvalConfig
from .evaluation import PolicyEvaluator
from .hooks import EvaluationEvent, Observer, Observers, SnapshotEvent
from .metrics import StepMetrics
from .supervised_loss import SupervisedExample, SupervisedUpdate


@dataclass(frozen=True)
class SupervisedTarget:
    answer: str
    reasoning: str = ""


@dataclass(frozen=True)
class LabeledProblem:
    problem: Problem
    target: SupervisedTarget


def encode_supervised_example(evaluator: PolicyEvaluator, row: LabeledProblem) -> SupervisedExample:
    messages = evaluator.renderer.render(row.problem)
    assistant = Message(role="assistant", content=row.target.answer)
    if row.target.reasoning:
        assistant["reasoning_content"] = row.target.reasoning
    prompt = evaluator.encode_messages(messages, add_generation_prompt=True)
    full = evaluator.encode_messages([*messages, assistant], add_generation_prompt=False)
    if full[:len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError("The target assistant turn must extend the student's generation prompt.")
    completion = tuple(full[len(prompt):])
    return SupervisedExample(tuple(prompt), completion, (1.0 / len(completion),) * len(completion))


@dataclass(frozen=True)
class SupervisedLossEvent:
    step: int
    loss: float
    metrics: Mapping[str, float]


class SupervisedTrainer:
    def __init__(
        self, backend: TrainingBackend[SupervisedUpdate], evaluator: PolicyEvaluator, evaluation: EvalConfig, *, seed: int = 0,
        metrics: Sequence[EvaluationMetric] = (),
    ) -> None:
        self.backend = backend
        self.evaluator = evaluator
        self.evaluation = evaluation
        self.metrics = tuple(metrics)
        self._sampling = SamplingParams(evaluation.max_tokens, evaluation.temperature, evaluator.stop_tokens, seed)
        self._after_loss = Observers[SupervisedLossEvent]()
        self._after_snapshot = Observers[SnapshotEvent]()
        self._after_evaluation = Observers[EvaluationEvent]()

    def register_after_loss_hook(self, callback: Observer[SupervisedLossEvent]) -> None:
        self._after_loss.callbacks.append(callback)

    def register_after_snapshot_hook(self, callback: Observer[SnapshotEvent]) -> None:
        self._after_snapshot.callbacks.append(callback)

    def register_after_evaluation_hook(self, callback: Observer[EvaluationEvent]) -> None:
        self._after_evaluation.callbacks.append(callback)

    async def _evaluate(self, step: int, policy: PolicyRef, problems: Sequence[Problem]) -> EvaluationEvent:
        groups, accuracy = await self.evaluator.evaluate(self.backend, policy, problems, self._sampling)
        report = self.evaluator.summarize(groups, self.metrics) if self.metrics else {}
        event = EvaluationEvent(step, groups, accuracy, report)
        await self._after_evaluation.emit(event)
        return event

    async def train(
        self, batches: Sequence[Sequence[LabeledProblem]], held_out: Sequence[Problem],
    ) -> AsyncIterator[StepMetrics]:
        if not batches or not all(batches) or not held_out:
            raise ValueError("Supply nonempty supervised batches and held-out problems.")
        if {row.problem.question for batch in batches for row in batch} & {row.question for row in held_out}:
            raise ValueError("Training and held-out questions must be disjoint.")

        policy = self.backend.current_policy
        await self._after_snapshot.emit(SnapshotEvent(0, 0, self.backend.save_checkpoint))
        initial = await self._evaluate(0, policy, held_out)
        yield StepMetrics(0, 0, eval_accuracy=initial.accuracy, eval_metrics=dict(initial.metrics))
        for step, batch in enumerate(batches, 1):
            examples = [encode_supervised_example(self.evaluator, row) for row in batch]

            async def report_loss(loss: float, metrics: Mapping[str, float]) -> None:
                await self._after_loss.emit(SupervisedLossEvent(step, loss, metrics))

            update = await self.backend.update(SupervisedUpdate("cross_entropy", examples), after_loss=report_loss)
            policy = update.policy
            await self._after_snapshot.emit(SnapshotEvent(step, step, self.backend.save_checkpoint))
            evaluation = None
            if step % self.evaluation.every == 0 or step == len(batches):
                evaluation = await self._evaluate(step, policy, held_out)
            yield StepMetrics(step, step, update.loss,
                              evaluation.accuracy if evaluation else None,
                              dict(evaluation.metrics) if evaluation else None)
