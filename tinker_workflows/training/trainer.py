"""Train a LoRA policy from groups of graded math rollouts."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import fmean

from transformers import PreTrainedTokenizerBase

from tinker_workflows.data.benchmarks import Problem
from tinker_workflows.evaluation.rendering import Renderer
from tinker_workflows.training.backend import PolicyRef, RLBackend, Rollout, SamplingParams, TrainingExample
from tinker_workflows.training.configs import EvalConfig, TrainerConfig
from tinker_workflows.training.hooks import (
    CreditEvent,
    EvaluationEvent,
    LossEvent,
    Observer,
    RewardEvent,
    SnapshotEvent,
    TrainerHooks,
    TrainingRolloutEvent,
    Transform,
)
from tinker_workflows.training.rl_strategies import GroupRelativeStrategy, RLStrategy, assign_advantages


@dataclass(frozen=True)
class RolloutGroup:
    problem: Problem
    prompt: list[int]
    completions: tuple[Rollout, ...]


@dataclass(frozen=True)
class StepMetrics:
    step: int
    optimizer_updates: int
    loss: float | None = None
    eval_accuracy: float | None = None


class SyncRLTrainer:
    """Sample, grade, and update a policy, yielding metrics for each batch."""

    def __init__(
        self,
        backend: RLBackend,
        config: TrainerConfig,
        evaluation: EvalConfig,
        renderer: Renderer,
        tokenizer: PreTrainedTokenizerBase,
        decode: Callable[[list[int]], str],
        *,
        strategy: RLStrategy | None = None,
    ) -> None:
        self.backend = backend
        self.config = config
        self.evaluation = evaluation
        self.renderer = renderer
        self.tokenizer = tokenizer
        self.decode = decode
        self.strategy = strategy if strategy is not None else GroupRelativeStrategy()
        self._hooks = TrainerHooks()
        stop = () if tokenizer.eos_token_id is None else (tokenizer.eos_token_id,)
        self._train_sampling = SamplingParams(config.max_tokens, config.temperature, stop)
        self._eval_sampling = SamplingParams(evaluation.max_tokens, evaluation.temperature, stop, seed=config.seed)

    def register_training_rollout_hook(
        self, callback: Transform[TrainingRolloutEvent, RolloutGroup],
    ) -> None:
        self._hooks.training_rollout.callbacks.append(callback)

    def register_reward_hook(self, callback: Transform[RewardEvent, tuple[float, ...]]) -> None:
        self._hooks.reward.callbacks.append(callback)

    def register_credit_hook(self, callback: Transform[CreditEvent, tuple[float, ...]]) -> None:
        self._hooks.credit.callbacks.append(callback)

    def register_after_loss_hook(self, callback: Observer[LossEvent]) -> None:
        self._hooks.after_loss.callbacks.append(callback)

    def register_after_snapshot_hook(self, callback: Observer[SnapshotEvent]) -> None:
        self._hooks.after_snapshot.callbacks.append(callback)

    def register_after_evaluation_hook(self, callback: Observer[EvaluationEvent]) -> None:
        self._hooks.after_evaluation.callbacks.append(callback)

    def _prompt(self, problem: Problem) -> list[int]:
        messages = self.renderer.render(problem)
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer.encode(rendered, add_special_tokens=False)

    async def _sample_groups(
        self, policy: PolicyRef, problems: Sequence[Problem], count: int, parameters: SamplingParams,
    ) -> list[RolloutGroup]:
        prompts = [self._prompt(problem) for problem in problems]
        completions = await self.backend.sample(policy, prompts, count=count, parameters=parameters)
        return [
            RolloutGroup(problem, prompt, group)
            for problem, prompt, group in zip(problems, prompts, completions, strict=True)
        ]

    def _correct(self, group: RolloutGroup, tokens: list[int]) -> bool:
        return self.renderer.formatter.grade(self.decode(tokens), group.problem["gold_answer"])[1]

    async def _training_group(self, step: int, policy: PolicyRef, original: RolloutGroup) -> RolloutGroup:
        async def resample(parameters: SamplingParams) -> RolloutGroup:
            completions, = await self.backend.sample(
                policy, [original.prompt], count=self.config.group_size, parameters=parameters,
            )
            return RolloutGroup(original.problem, original.prompt, completions)

        event = TrainingRolloutEvent(step, self._train_sampling, resample)
        group = await self._hooks.training_rollout.apply(event, original)
        if (
            group.problem != original.problem
            or group.prompt != original.prompt
            or len(group.completions) != len(original.completions)
        ):
            raise ValueError("A training rollout hook must preserve the problem, prompt, and group size.")
        return group

    async def _training_examples(self, step: int, groups: Sequence[RolloutGroup]) -> list[TrainingExample]:
        examples: list[TrainingExample] = []
        has_credit = False
        for group in groups:
            correct = tuple(self._correct(group, rollout.tokens) for rollout in group.completions)
            rewards = await self._hooks.reward.apply(RewardEvent(step, group, correct), tuple(map(float, correct)))
            if len(rewards) != len(correct) or not all(map(isfinite, rewards)):
                raise ValueError("Reward hooks must return one finite reward for each rollout.")
            completions = tuple(rollout.tokens for rollout in group.completions)
            advantages = assign_advantages(self.strategy, rewards, completions)
            if min(rewards) == max(rewards) and not any(any(row) for row in advantages):
                continue
            for index, (rollout, assigned) in enumerate(zip(group.completions, advantages, strict=True)):
                credit = await self._hooks.credit.apply(CreditEvent(step, group, index), assigned)
                if len(credit) != len(rollout.tokens) or not all(map(isfinite, credit)):
                    raise ValueError("Credit hooks must return one finite advantage for each completion token.")
                has_credit = has_credit or any(credit)
                if rollout.tokens:
                    examples.append(TrainingExample(group.prompt, rollout, credit))
        return examples if has_credit else []

    async def _evaluate(self, step: int, policy: PolicyRef, problems: Sequence[Problem]) -> float:
        groups = await self._sample_groups(policy, problems, 1, self._eval_sampling)
        accuracy = fmean(self._correct(group, group.completions[0].tokens) for group in groups)
        await self._hooks.after_evaluation.emit(EvaluationEvent(step, tuple(groups), accuracy))
        return accuracy

    async def train(
        self, train_problems: Sequence[Problem], eval_problems: Sequence[Problem],
    ) -> AsyncIterator[StepMetrics]:
        config = self.config
        width = config.groups_per_step
        _validate_training_sets(config, train_problems, eval_problems)

        policy = self.backend.current_policy
        optimizer_updates = 0
        await self._hooks.after_snapshot.emit(SnapshotEvent(0, 0, self.backend.save_checkpoint))
        yield StepMetrics(step=0, optimizer_updates=0, eval_accuracy=await self._evaluate(0, policy, eval_problems))

        for step in range(1, config.steps + 1):
            batch = train_problems[(step - 1) * width:step * width]
            groups = await self._sample_groups(policy, batch, config.group_size, self._train_sampling)
            groups = await asyncio.gather(*(self._training_group(step, policy, group) for group in groups))
            examples = await self._training_examples(step, groups)
            loss = None
            if examples:
                async def report_loss(loss: float, metrics: Mapping[str, float]) -> None:
                    await self._hooks.after_loss.emit(LossEvent(step, tuple(groups), tuple(examples), metrics, loss))

                update = await self.backend.update(examples, after_loss=report_loss)
                policy = update.policy
                loss = update.loss
                optimizer_updates += 1
                await self._hooks.after_snapshot.emit(SnapshotEvent(step, optimizer_updates, self.backend.save_checkpoint))
            accuracy = None
            if step % self.evaluation.every == 0 or step == config.steps:
                accuracy = await self._evaluate(step, policy, eval_problems)
            yield StepMetrics(step, optimizer_updates, loss, accuracy)


def _validate_training_sets(
    config: TrainerConfig, train_problems: Sequence[Problem], eval_problems: Sequence[Problem],
) -> None:
    if len(train_problems) < config.steps * config.groups_per_step or not eval_problems:
        raise ValueError("Supply enough training problems for every batch and at least one held-out problem.")
    if {row["question"] for row in train_problems} & {row["question"] for row in eval_problems}:
        raise ValueError("Training and held-out questions must be disjoint.")
