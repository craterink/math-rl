"""Train a LoRA policy from groups of graded math rollouts."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from statistics import fmean

import tinker
from transformers import PreTrainedTokenizerBase

from tinker_workflows.data.benchmarks import Problem
from tinker_workflows.evaluation.rendering import Renderer
from tinker_workflows.training.configs import EvalConfig, TrainerConfig
from tinker_workflows.training.rl_loss import RLLoss, TinkerRLLoss
from tinker_workflows.training.rl_strategies import GroupRelativeStrategy, RLStrategy, assign_advantages


@dataclass(frozen=True)
class RolloutGroup:
    problem: Problem
    prompt: list[int]
    completions: tuple[tinker.SampledSequence, ...]


@dataclass(frozen=True)
class StepMetrics:
    step: int
    optimizer_updates: int
    loss: float | None = None
    eval_accuracy: float | None = None


class TinkerRLTrainer:
    """Sample, grade, and update a policy, yielding metrics for each batch."""

    def __init__(
        self,
        config: TrainerConfig,
        evaluation: EvalConfig,
        renderer: Renderer,
        tokenizer: PreTrainedTokenizerBase,
        decode: Callable[[list[int]], str],
        *,
        strategy: RLStrategy | None = None,
    ) -> None:
        self.config = config
        self.evaluation = evaluation
        self.renderer = renderer
        self.tokenizer = tokenizer
        self.decode = decode
        self.strategy = strategy if strategy is not None else GroupRelativeStrategy()
        self.loss: RLLoss = TinkerRLLoss(config.loss) if isinstance(config.loss, str) else config.loss
        stop = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None
        self._train_sampling = tinker.SamplingParams(
            max_tokens=config.max_tokens, temperature=config.temperature, stop=stop,
        )
        self._eval_sampling = tinker.SamplingParams(
            max_tokens=evaluation.max_tokens, temperature=evaluation.temperature, stop=stop, seed=config.seed,
        )
        self._slots = asyncio.Semaphore(config.concurrency)

    async def _sample(
        self, sampler: tinker.SamplingClient, problem: Problem, count: int, parameters: tinker.SamplingParams,
    ) -> RolloutGroup:
        messages = self.renderer.render(problem)
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt = self.tokenizer.encode(rendered, add_special_tokens=False)
        async with self._slots:
            result = await sampler.sample(
                prompt=tinker.ModelInput.from_ints(prompt), num_samples=count, sampling_params=parameters,
            )
        return RolloutGroup(problem, prompt, tuple(result.sequences))

    def _correct(self, group: RolloutGroup, tokens: list[int]) -> bool:
        return self.renderer.formatter.grade(self.decode(tokens), group.problem["gold_answer"])[1]

    def _assemble_training_datums(self, groups: Sequence[RolloutGroup]) -> tuple[list[tinker.Datum], int]:
        datums: list[tinker.Datum] = []
        token_count = 0
        for group in groups:
            rewards = tuple(float(self._correct(group, rollout.tokens)) for rollout in group.completions)
            completions = tuple(rollout.tokens for rollout in group.completions)
            advantages = assign_advantages(self.strategy, rewards, completions)
            if not any(any(row) for row in advantages):
                continue
            for rollout, credit in zip(group.completions, advantages, strict=True):
                if rollout.tokens:
                    token_count += len(rollout.tokens)
                    datums.append(self.loss.pack_training_datum(group.prompt, rollout, credit))
        return datums, token_count

    async def _evaluate(self, sampler: tinker.SamplingClient, problems: Sequence[Problem]) -> float:
        groups = await asyncio.gather(*(self._sample(sampler, row, 1, self._eval_sampling) for row in problems))
        return fmean(self._correct(group, group.completions[0].tokens) for group in groups)

    async def train(
        self, train_problems: Sequence[Problem], eval_problems: Sequence[Problem],
    ) -> AsyncIterator[StepMetrics]:
        config = self.config
        width = config.groups_per_step
        _validate_training_sets(config, train_problems, eval_problems)

        with tinker.ServiceClient() as service:
            client = await service.create_lora_training_client(
                base_model=config.model, rank=config.rank, seed=config.seed,
                train_mlp="mlp" in config.targets, train_attn="attn" in config.targets,
                train_unembed="unembed" in config.targets, optimizer=config.optimizer.algorithm,
            )
            sampler = await client.save_weights_and_get_sampling_client(
                record_stability_info=self.loss.requires_rollout_provenance,
            )
            optimizer_updates = 0
            yield StepMetrics(step=0, optimizer_updates=0, eval_accuracy=await self._evaluate(sampler, eval_problems))

            for step in range(1, config.steps + 1):
                batch = train_problems[(step - 1) * width:step * width]
                groups = await asyncio.gather(*(
                    self._sample(sampler, row, config.group_size, self._train_sampling) for row in batch
                ))
                datums, token_count = self._assemble_training_datums(groups)
                loss = None
                if datums:
                    result = await client.forward_backward(datums, loss_fn=self.loss.name)
                    loss = float(result.metrics["loss:sum"]) / token_count
                    await client.optim_step(config.optimizer.params)
                    optimizer_updates += 1
                    sampler = await client.save_weights_and_get_sampling_client(
                        record_stability_info=self.loss.requires_rollout_provenance,
                    )
                accuracy = None
                if step % self.evaluation.every == 0 or step == config.steps:
                    accuracy = await self._evaluate(sampler, eval_problems)
                yield StepMetrics(step, optimizer_updates, loss, accuracy)


def _validate_training_sets(
    config: TrainerConfig, train_problems: Sequence[Problem], eval_problems: Sequence[Problem],
) -> None:
    if len(train_problems) < config.steps * config.groups_per_step or not eval_problems:
        raise ValueError("Supply enough training problems for every batch and at least one held-out problem.")
    if {row["question"] for row in train_problems} & {row["question"] for row in eval_problems}:
        raise ValueError("Training and held-out questions must be disjoint.")
