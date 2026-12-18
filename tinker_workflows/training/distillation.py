"""Collect teacher traces and manage a supervised distillation experiment."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import batched
import json
from pathlib import Path

from tinker_workflows.data.benchmarks import Problem

from .backend import FixedPolicySampler, ManagedTrainingBackend, Rollout, SamplingParams
from .configs import EvalConfig
from .evaluation import PolicyEvaluator, RolloutGroup
from .hooks import EvaluationEvent
from .sft_trainer import LabeledProblem, SupervisedTarget, SupervisedTrainer
from .supervised_loss import SupervisedUpdate


@dataclass(frozen=True)
class DistillationRunner:
    teacher: FixedPolicySampler
    student: ManagedTrainingBackend[SupervisedUpdate]
    teacher_evaluator: PolicyEvaluator
    student_evaluator: PolicyEvaluator
    accept: Callable[[Problem, Rollout], SupervisedTarget | None]
    teacher_sampling: SamplingParams
    evaluation: EvalConfig
    batch_size: int
    output: Path
    seed: int = 0
    extra_metrics: Callable[[EvaluationEvent], Mapping[str, float]] | None = None
    checkpoint_score: Callable[[Mapping[str, float]], tuple[float, ...]] | None = None

    async def collect_teacher_traces(self, problems: Sequence[Problem]) -> dict[str, SupervisedTarget]:
        """Collect one accepted target per distinct question."""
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
            target = self.accept(group.problem, rollout)
            if target is not None:
                targets[group.problem["question"]] = target
        return targets

    def _evaluation_sampling(self, evaluator: PolicyEvaluator) -> SamplingParams:
        return SamplingParams(
            self.evaluation.max_tokens, self.evaluation.temperature, evaluator.stop_tokens, self.seed,
        )

    async def evaluate_teacher(
        self, problems: Sequence[Problem], *, name: str = "teacher",
    ) -> tuple[tuple[RolloutGroup, ...], float]:
        async with self.teacher.open() as teacher:
            groups, accuracy = await self.teacher_evaluator.evaluate(
                teacher, teacher.policy, problems, self._evaluation_sampling(self.teacher_evaluator),
            )
        self._log_evaluation(name, groups, accuracy)
        return groups, accuracy

    def _scores(self, event: EvaluationEvent) -> dict[str, float]:
        extra = self.extra_metrics(event) if self.extra_metrics is not None else {}
        return {**extra, "accuracy": event.accuracy}

    def _log_evaluation(self, name: str, groups: tuple[RolloutGroup, ...], accuracy: float) -> None:
        scores = self._scores(EvaluationEvent(0, groups, accuracy))
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / f"{name}.json").open("x") as output:
            print(json.dumps(scores, allow_nan=False), file=output)
        print(json.dumps({name: scores}, allow_nan=False), flush=True)

    async def distill_student(
        self, fallback: Sequence[LabeledProblem], traces: Mapping[str, SupervisedTarget],
        development: Sequence[Problem],
    ) -> str:
        """Train on accepted traces and fallback labels, returning the best development checkpoint."""
        if not traces:
            raise ValueError("No accepted teacher traces.")
        self.output.mkdir(parents=True, exist_ok=True)
        labeled = []
        with (self.output / "targets.jsonl").open("x") as output:
            for row in fallback:
                question = row.problem["question"]
                target = traces.get(question, row.target)
                labeled.append(LabeledProblem(row.problem, target))
                source = "teacher" if question in traces else "fallback"
                print(json.dumps({"eval_index": row.problem["eval_index"], "source": source, **asdict(target)}), file=output)

        best: tuple[float, ...] | None = None
        best_path: str | None = None
        async with self.student.open() as backend:
            trainer = SupervisedTrainer(backend, self.student_evaluator, self.evaluation, seed=self.seed)
            with (
                (self.output / "metrics.jsonl").open("x", buffering=1) as metrics,
                (self.output / "dev.jsonl").open("x", buffering=1) as evaluations,
            ):

                async def select(event: EvaluationEvent) -> None:
                    nonlocal best, best_path
                    scores = self._scores(event)
                    line = json.dumps({"dev_step": event.step, **scores}, allow_nan=False)
                    print(line, file=evaluations)
                    print(line, flush=True)
                    score = self.checkpoint_score(scores) if self.checkpoint_score is not None else (event.accuracy,)
                    if event.step and (best is None or score > best):
                        best_path = await backend.save_checkpoint(f"distillation-dev-best-{event.step}")
                        best = score

                trainer.register_after_evaluation_hook(select)
                async for step in trainer.train(list(batched(labeled, self.batch_size)), development):
                    print(json.dumps(asdict(step), allow_nan=False), file=metrics)

        assert best_path is not None
        (self.output / "checkpoint.json").write_text(json.dumps({"sampler": best_path}) + "\n")
        return best_path

    async def evaluate_student(
        self, checkpoint: str, problems: Sequence[Problem], *, name: str = "student",
    ) -> tuple[tuple[RolloutGroup, ...], float]:
        async with self.student.checkpoint_sampler(checkpoint).open() as student:
            groups, accuracy = await self.student_evaluator.evaluate(
                student, student.policy, problems, self._evaluation_sampling(self.student_evaluator),
            )
        self._log_evaluation(name, groups, accuracy)
        return groups, accuracy
