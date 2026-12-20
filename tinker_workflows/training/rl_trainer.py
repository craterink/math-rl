"""Train a LoRA policy from groups of graded math rollouts."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence

from transformers import PreTrainedTokenizerBase

from tinker_workflows.data.benchmarks import Problem
from tinker_workflows.evaluation.metrics import EvaluationMetric
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.training.backend import PolicyRef, RLBackend, SamplingParams, TrainingExample
from tinker_workflows.training.configs import EvalConfig, TrainerConfig
from tinker_workflows.training.evaluation import PolicyEvaluator, RolloutGroup as RolloutGroup
from tinker_workflows.training.metrics import StepMetrics as StepMetrics
from tinker_workflows.training.hooks import (
    EvaluationEvent,
    LossEvent,
    Observer,
    SnapshotEvent,
    TrainerHooks,
    TrainingRolloutEvent,
)
from tinker_workflows.training.rl_loss import RLLossName, RLUpdate
from tinker_workflows.training.rl_strategies import GroupRelativeStrategy, RLStrategy, assign_advantages


class SyncRLTrainer:
    """Sample, grade, and update a policy, yielding metrics for each batch."""

    def __init__(
        self,
        backend: RLBackend,
        config: TrainerConfig,
        evaluation: EvalConfig,
        renderer: MessageRenderer,
        tokenizer: PreTrainedTokenizerBase,
        decode: Callable[[list[int]], str],
        *,
        strategy: RLStrategy | None = None,
        loss: RLLossName | None = None,
        metrics: Sequence[EvaluationMetric] = (),
    ) -> None:
        self.backend = backend
        self.config = config
        self.evaluation = evaluation
        self.renderer = renderer
        self.tokenizer = tokenizer
        self.decode = decode
        self._evaluator = PolicyEvaluator(renderer, tokenizer, decode)
        self.strategy = strategy if strategy is not None else GroupRelativeStrategy()
        self.rl_loss: RLLossName = self.backend.default_rl_loss if loss is None else loss
        self.metrics = tuple(metrics)
        self._hooks = TrainerHooks()
        stop = self._evaluator.stop_tokens
        self._train_sampling = SamplingParams(config.max_tokens, config.temperature, stop)
        self._eval_sampling = SamplingParams(evaluation.max_tokens, evaluation.temperature, stop, seed=config.seed)

    def register_training_rollout_hook(
        self, callback: Observer[TrainingRolloutEvent],
    ) -> None:
        self._hooks.training_rollout.callbacks.append(callback)

    def register_after_loss_hook(self, callback: Observer[LossEvent]) -> None:
        self._hooks.after_loss.callbacks.append(callback)

    def register_after_snapshot_hook(self, callback: Observer[SnapshotEvent]) -> None:
        self._hooks.after_snapshot.callbacks.append(callback)

    def register_after_evaluation_hook(self, callback: Observer[EvaluationEvent]) -> None:
        self._hooks.after_evaluation.callbacks.append(callback)

    def _training_examples(self, groups: Sequence[RolloutGroup]) -> list[TrainingExample]:
        examples: list[TrainingExample] = []
        for group in groups:
            rewards = tuple(float(self._evaluator.correct(group.problem, rollout)) for rollout in group.completions)
            completions = tuple(rollout.tokens for rollout in group.completions)
            advantages = assign_advantages(self.strategy, rewards, completions)
            if not any(any(row) for row in advantages):
                continue
            for rollout, assigned in zip(group.completions, advantages, strict=True):
                if rollout.tokens:
                    examples.append(TrainingExample(group.prompt, rollout, assigned))
        return examples

    async def _evaluate(self, step: int, policy: PolicyRef, problems: Sequence[Problem]) -> EvaluationEvent:
        groups, accuracy = await self._evaluator.evaluate(self.backend, policy, problems, self._eval_sampling)
        report = self._evaluator.summarize(groups, self.metrics) if self.metrics else {}
        event = EvaluationEvent(step, groups, accuracy, report)
        await self._hooks.after_evaluation.emit(event)
        return event

    async def train(
        self, train_problems: Sequence[Problem], eval_problems: Sequence[Problem],
    ) -> AsyncIterator[StepMetrics]:
        config = self.config
        width = config.groups_per_step
        _validate_training_sets(config, train_problems, eval_problems)

        policy = self.backend.current_policy
        optimizer_updates = 0
        await self._hooks.after_snapshot.emit(SnapshotEvent(0, 0, self.backend.save_checkpoint))
        initial = await self._evaluate(0, policy, eval_problems)
        yield StepMetrics(step=0, optimizer_updates=0, eval_accuracy=initial.accuracy, eval_metrics=dict(initial.metrics))

        for step in range(1, config.steps + 1):
            batch = train_problems[(step - 1) * width:step * width]
            groups = await self._evaluator.sample_groups(self.backend, policy, batch, config.group_size, self._train_sampling)
            for group in groups:
                await self._hooks.training_rollout.emit(TrainingRolloutEvent(step, group))
            examples = self._training_examples(groups)
            loss = None
            if examples:
                async def report_loss(loss: float, metrics: Mapping[str, float]) -> None:
                    await self._hooks.after_loss.emit(LossEvent(step, tuple(groups), tuple(examples), metrics, loss))

                update = await self.backend.update(RLUpdate(self.rl_loss, examples), after_loss=report_loss)
                policy = update.policy
                loss = update.loss
                optimizer_updates += 1
                await self._hooks.after_snapshot.emit(SnapshotEvent(step, optimizer_updates, self.backend.save_checkpoint))
            evaluation = None
            if step % self.evaluation.every == 0 or step == config.steps:
                evaluation = await self._evaluate(step, policy, eval_problems)
            yield StepMetrics(step, optimizer_updates, loss,
                              evaluation.accuracy if evaluation else None,
                              dict(evaluation.metrics) if evaluation else None)


def _validate_training_sets(
    config: TrainerConfig, train_problems: Sequence[Problem], eval_problems: Sequence[Problem],
) -> None:
    if len(train_problems) < config.steps * config.groups_per_step or not eval_problems:
        raise ValueError("Supply enough training problems for every batch and at least one held-out problem.")
    if {row.question for row in train_problems} & {row.question for row in eval_problems}:
        raise ValueError("Training and held-out questions must be disjoint.")
