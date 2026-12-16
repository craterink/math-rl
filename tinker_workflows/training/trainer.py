"""Train a LoRA policy from groups of graded math rollouts."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import mean
from typing import Literal

import tinker
from transformers import PreTrainedTokenizerBase

from tinker_workflows.data.benchmarks import Problem
from tinker_workflows.evaluation.rendering import Renderer

Loss = Literal["importance_sampling", "ppo", "cispo", "dro", "gspo", "stable_reinforce"]
Target = Literal["mlp", "attn", "unembed"]


@dataclass(frozen=True)
class TrainerConfig:
    model: str
    rank: int
    steps: int = 4
    groups_per_step: int = 8
    group_size: int = 8
    max_tokens: int = 2048
    temperature: float = 1.0
    loss: Loss = "importance_sampling"
    learning_rate: float = 4e-5
    targets: tuple[Target, ...] = ("mlp", "attn", "unembed")
    concurrency: int = 16
    seed: int = 0

    def __post_init__(self) -> None:
        sizes = self.rank, self.steps, self.groups_per_step, self.max_tokens, self.concurrency
        if min(sizes) < 1 or self.group_size < 2 or not self.targets:
            raise ValueError("Use positive run sizes, at least two rollouts per group, and at least one LoRA target.")
        if not 0 < self.learning_rate < float("inf") or not isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("Use a finite positive learning rate and finite nonnegative sampling temperature.")


@dataclass(frozen=True)
class EvalConfig:
    budgets: tuple[int, ...]
    every: int = 1
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if not self.budgets or min(self.budgets) < 1 or self.every < 1:
            raise ValueError("Use positive evaluation budgets and cadence.")
        if not isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("Use a finite nonnegative evaluation temperature.")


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
    eval_accuracy: dict[int, float] | None = None


def training_datum(
    prompt: list[int],
    rollout: tinker.SampledSequence,
    advantages: Sequence[float],
    *,
    record_stability: bool,
) -> tinker.Datum:
    tokens = prompt + rollout.tokens
    prefix = len(prompt) - 1
    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": tokens[1:],
            "logprobs": [0.0] * prefix + rollout.logprobs,
            "advantages": [0.0] * prefix + list(advantages),
        },
    )
    if not record_stability:
        return datum
    sequence_id = rollout.sequence_id
    if not sequence_id:
        raise ValueError("The selected loss requires recorded rollout provenance.")
    prompt_span = tinker.PromptProvenanceSpan
    sample_span = tinker.SampledProvenanceSpan
    model_spans = [prompt_span(sequence_id=sequence_id, offset=0, length=len(prompt))]
    if len(rollout.tokens) > 1:
        model_spans.append(sample_span(sequence_id=sequence_id, offset=0, length=len(rollout.tokens) - 1))
    loss_spans = [sample_span(sequence_id=sequence_id, offset=0, length=len(rollout.tokens))]
    if prefix:
        loss_spans.insert(0, prompt_span(sequence_id=sequence_id, offset=1, length=prefix))
    return datum.with_provenance(model_input=model_spans, loss_fn_inputs=loss_spans)


class TinkerRLTrainer:
    """Sample, grade, and update a policy, yielding metrics for each batch."""

    def __init__(
        self,
        config: TrainerConfig,
        evaluation: EvalConfig,
        renderer: Renderer,
        tokenizer: PreTrainedTokenizerBase,
        decode: Callable[[list[int]], str],
    ) -> None:
        self.config = config
        self.evaluation = evaluation
        self.renderer = renderer
        self.tokenizer = tokenizer
        self.decode = decode
        self._record_stability = config.loss == "stable_reinforce"
        stop = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None
        self._train_sampling = tinker.SamplingParams(
            max_tokens=config.max_tokens, temperature=config.temperature, stop=stop,
        )
        self._eval_sampling = tinker.SamplingParams(
            max_tokens=max(evaluation.budgets), temperature=evaluation.temperature, stop=stop, seed=config.seed,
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

    def _training_data(self, groups: Sequence[RolloutGroup]) -> tuple[list[tinker.Datum], int]:
        datums: list[tinker.Datum] = []
        token_count = 0
        for group in groups:
            rewards = [float(self._correct(group, rollout.tokens)) for rollout in group.completions]
            baseline = mean(rewards)
            if not 0 < baseline < 1:
                continue
            for rollout, reward in zip(group.completions, rewards, strict=True):
                if rollout.tokens:
                    token_count += len(rollout.tokens)
                    advantages = [reward - baseline] * len(rollout.tokens)
                    datums.append(training_datum(
                        group.prompt, rollout, advantages, record_stability=self._record_stability,
                    ))
        return datums, token_count

    async def _evaluate(self, sampler: tinker.SamplingClient, problems: Sequence[Problem]) -> dict[int, float]:
        groups = await asyncio.gather(*(self._sample(sampler, row, 1, self._eval_sampling) for row in problems))
        return {
            budget: mean(self._correct(group, group.completions[0].tokens[:budget]) for group in groups)
            for budget in self.evaluation.budgets
        }

    async def train(
        self, train_problems: Sequence[Problem], eval_problems: Sequence[Problem],
    ) -> AsyncIterator[StepMetrics]:
        config = self.config
        width = config.groups_per_step
        if len(train_problems) < config.steps * width or not eval_problems:
            raise ValueError("Supply enough training problems for every batch and at least one held-out problem.")
        if {row["question"] for row in train_problems} & {row["question"] for row in eval_problems}:
            raise ValueError("Training and held-out questions must be disjoint.")

        with tinker.ServiceClient() as service:
            client = await service.create_lora_training_client(
                base_model=config.model, rank=config.rank, seed=config.seed,
                train_mlp="mlp" in config.targets, train_attn="attn" in config.targets,
                train_unembed="unembed" in config.targets,
            )
            sampler = await client.save_weights_and_get_sampling_client(record_stability_info=self._record_stability)
            optimizer_updates = 0
            yield StepMetrics(step=0, optimizer_updates=0, eval_accuracy=await self._evaluate(sampler, eval_problems))

            for step in range(1, config.steps + 1):
                batch = train_problems[(step - 1) * width:step * width]
                groups = await asyncio.gather(*(
                    self._sample(sampler, row, config.group_size, self._train_sampling) for row in batch
                ))
                datums, token_count = self._training_data(groups)
                loss = None
                if datums:
                    result = await client.forward_backward(datums, loss_fn=config.loss)
                    loss = float(result.metrics["loss:sum"]) / token_count
                    await client.optim_step(tinker.AdamParams(learning_rate=config.learning_rate))
                    optimizer_updates += 1
                    sampler = await client.save_weights_and_get_sampling_client(
                        record_stability_info=self._record_stability,
                    )
                accuracy = None
                if step % self.evaluation.every == 0 or step == config.steps:
                    accuracy = await self._evaluate(sampler, eval_problems)
                yield StepMetrics(step, optimizer_updates, loss, accuracy)
