"""Batch sampling and policy updates for an RL training run."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol

import tinker

from tinker_workflows.training.configs import TinkerBackendConfig
from tinker_workflows.training.rl_loss import RLLoss, TinkerRLLoss


@dataclass(frozen=True)
class PolicyRef:
    """Identify a sampleable revision within one backend run."""

    version: int


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int
    temperature: float
    stop_tokens: tuple[int, ...] = ()
    seed: int | None = None
    top_p: float = 1.0
    top_k: int = -1


@dataclass(frozen=True)
class Rollout:
    tokens: list[int]
    logprobs: list[float]
    stop_reason: str
    sequence_id: str | None = None


@dataclass(frozen=True)
class TrainingExample:
    prompt: list[int]
    rollout: Rollout
    advantages: Sequence[float]


@dataclass(frozen=True)
class UpdateResult:
    policy: PolicyRef
    loss: float


AfterLoss = Callable[[float, Mapping[str, float]], Awaitable[None]]


class RLBackend(Protocol):
    """An open backend serving one run's policy and optimizer."""

    @property
    def current_policy(self) -> PolicyRef: ...

    async def sample(
        self, policy: PolicyRef, prompts: Sequence[list[int]], *, count: int, parameters: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        """Draw `count` completions per prompt and return groups in prompt order."""
        ...

    async def update(
        self, examples: Sequence[TrainingExample], *, after_loss: AfterLoss | None = None,
    ) -> UpdateResult: ...

    async def save_checkpoint(self, name: str) -> str: ...


class TinkerRLBackend:
    """Own Tinker rollout sampling, loss packing, and optimizer steps."""

    def __init__(
        self, config: TinkerBackendConfig, client: tinker.TrainingClient, sampler: tinker.SamplingClient, loss: RLLoss,
    ) -> None:
        self._client = client
        self._sampler = sampler
        self._loss = loss
        self._optimizer = config.optimizer.params
        self._sampling_semaphore = asyncio.Semaphore(config.concurrency)
        self._policy = PolicyRef(0)

    @classmethod
    @asynccontextmanager
    async def open(cls, config: TinkerBackendConfig) -> AsyncIterator[TinkerRLBackend]:
        loss = TinkerRLLoss(config.loss) if isinstance(config.loss, str) else config.loss
        with tinker.ServiceClient() as service:
            client = await service.create_lora_training_client(
                base_model=config.model, rank=config.rank, seed=config.seed,
                train_mlp="mlp" in config.targets, train_attn="attn" in config.targets,
                train_unembed="unembed" in config.targets, optimizer=config.optimizer.algorithm,
            )
            sampler = await client.save_weights_and_get_sampling_client(
                record_stability_info=loss.requires_rollout_provenance,
            )
            yield cls(config, client, sampler, loss)

    @property
    def current_policy(self) -> PolicyRef:
        return self._policy

    async def sample(
        self, policy: PolicyRef, prompts: Sequence[list[int]], *, count: int, parameters: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        if policy != self._policy:
            raise ValueError("This backend only samples from its current policy.")
        sampler = self._sampler
        sampling = tinker.SamplingParams(
            max_tokens=parameters.max_tokens, temperature=parameters.temperature,
            stop=list(parameters.stop_tokens) or None, seed=parameters.seed,
            top_p=parameters.top_p, top_k=parameters.top_k,
        )

        async def sample_prompt(prompt: list[int]) -> tuple[Rollout, ...]:
            async with self._sampling_semaphore:
                response = await sampler.sample(
                    prompt=tinker.ModelInput.from_ints(prompt), num_samples=count, sampling_params=sampling,
                )
            return tuple(
                Rollout(sequence.tokens, sequence.logprobs, sequence.stop_reason, sequence.sequence_id)
                for sequence in response.sequences
            )

        return await asyncio.gather(*(sample_prompt(prompt) for prompt in prompts))

    async def update(
        self, examples: Sequence[TrainingExample], *, after_loss: AfterLoss | None = None,
    ) -> UpdateResult:
        datums = [
            self._loss.pack_training_datum(example.prompt, example.rollout, example.advantages)
            for example in examples
        ]
        result = await self._client.forward_backward(datums, loss_fn=self._loss.name)
        loss = float(result.metrics["loss:sum"]) / sum(len(example.rollout.tokens) for example in examples)
        if after_loss is not None:
            await after_loss(loss, result.metrics.copy())
        await self._client.optim_step(self._optimizer)
        self._sampler = await self._client.save_weights_and_get_sampling_client(
            record_stability_info=self._loss.requires_rollout_provenance,
        )
        self._policy = PolicyRef(self._policy.version + 1)
        return UpdateResult(self._policy, loss)

    async def save_checkpoint(self, name: str) -> str:
        weights = await self._client.save_weights_for_sampler(name)
        return weights.path
