"""Collect teacher traces and manage a supervised distillation experiment."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import batched

from tinker_workflows.data.benchmarks import Problem

from .backend import FixedPolicySampler, ManagedBackend, ManagedTrainingBackend, SamplingParams
from .configs import EvalConfig
from .evaluation import PolicyEvaluator
from .hooks import EvaluationEvent
from .metrics import StepMetrics
from .sft_trainer import LabeledProblem, SupervisedTarget, SupervisedTrainer
from .supervised_loss import SupervisedUpdate


@dataclass(frozen=True)
class DevelopmentMetrics:
    step: int
    scores: Mapping[str, float]


@dataclass(frozen=True)
class DistillationResult:
    final_checkpoint: str
    best_checkpoint: str
    best_step: int
    training_metrics: tuple[StepMetrics, ...]
    development_metrics: tuple[DevelopmentMetrics, ...]


@dataclass(frozen=True)
class DistillationRunner:
    teacher: ManagedBackend[FixedPolicySampler]
    student: ManagedTrainingBackend[SupervisedUpdate]
    teacher_evaluator: PolicyEvaluator
    student_evaluator: PolicyEvaluator
    teacher_sampling: SamplingParams
    evaluation: EvalConfig
    batch_size: int
    seed: int = 0
    extra_metrics: Callable[[EvaluationEvent], Mapping[str, float]] | None = None
    checkpoint_score: Callable[[Mapping[str, float]], tuple[float, ...]] | None = None

    async def collect_teacher_traces(
        self, problems: Sequence[Problem], *,
        decode_target: Callable[[list[int]], SupervisedTarget] | None = None,
    ) -> list[LabeledProblem]:
        """Sample one completion per distinct question and construct supervised targets."""
        unique: dict[str, Problem] = {}
        for problem in problems:
            unique.setdefault(problem["question"], problem)

        async with self.teacher.open() as teacher:
            groups = await self.teacher_evaluator.sample_groups(
                teacher, teacher.policy, list(unique.values()), 1, self.teacher_sampling,
            )
        targets = {}
        for group in groups:
            (rollout,) = group.completions
            target = (
                SupervisedTarget(self.teacher_evaluator.decode(rollout.tokens))
                if decode_target is None else decode_target(rollout.tokens)
            )
            targets[group.problem["question"]] = target
        return [LabeledProblem(row, targets[row["question"]]) for row in problems]

    def _evaluation_sampling(self, evaluator: PolicyEvaluator) -> SamplingParams:
        return SamplingParams(
            self.evaluation.max_tokens, self.evaluation.temperature, evaluator.stop_tokens, self.seed,
        )

    async def evaluate_teacher(self, problems: Sequence[Problem]) -> dict[str, float]:
        async with self.teacher.open() as teacher:
            groups, accuracy = await self.teacher_evaluator.evaluate(
                teacher, teacher.policy, problems, self._evaluation_sampling(self.teacher_evaluator),
            )
        return self._scores(EvaluationEvent(0, groups, accuracy))

    def _scores(self, event: EvaluationEvent) -> dict[str, float]:
        extra = self.extra_metrics(event) if self.extra_metrics is not None else {}
        return {**extra, "accuracy": event.accuracy}

    async def distill_student(
        self, labeled: Sequence[LabeledProblem], development: Sequence[Problem],
    ) -> DistillationResult:
        """Train on labeled problems and return the final and best student checkpoints and metrics."""
        training_metrics: list[StepMetrics] = []
        development_metrics: list[DevelopmentMetrics] = []
        best_score: tuple[float, ...] | None = None
        best_checkpoint: str | None = None
        best_step = 0

        async with self.student.open() as backend:
            trainer = SupervisedTrainer(backend, self.student_evaluator, self.evaluation, seed=self.seed)

            async def select(event: EvaluationEvent) -> None:
                nonlocal best_score, best_checkpoint, best_step
                scores = self._scores(event)
                development_metrics.append(DevelopmentMetrics(event.step, scores))
                score = self.checkpoint_score(scores) if self.checkpoint_score is not None else (event.accuracy,)
                if event.step and (best_score is None or score > best_score):
                    best_checkpoint = await backend.save_checkpoint(f"distillation-dev-best-{event.step}")
                    best_score = score
                    best_step = event.step

            trainer.register_after_evaluation_hook(select)
            async for step in trainer.train(list(batched(labeled, self.batch_size)), development):
                training_metrics.append(step)

            assert best_checkpoint is not None
            final_step = training_metrics[-1].step
            final_checkpoint = best_checkpoint if best_step == final_step else await backend.save_checkpoint(
                f"distillation-final-{final_step}"
            )

        return DistillationResult(
            final_checkpoint, best_checkpoint, best_step,
            tuple(training_metrics), tuple(development_metrics),
        )

    async def evaluate_student(self, checkpoint: str, problems: Sequence[Problem]) -> dict[str, float]:
        async with self.student.checkpoint_sampler(checkpoint).open() as student:
            groups, accuracy = await self.student_evaluator.evaluate(
                student, student.policy, problems, self._evaluation_sampling(self.student_evaluator),
            )
        return self._scores(EvaluationEvent(0, groups, accuracy))
