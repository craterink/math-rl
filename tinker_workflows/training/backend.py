"""Batch sampling and policy updates for an RL training run."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Protocol, TypeVar

import tinker

from tinker_workflows.training.configs import TinkerLoRABackendConfig
from tinker_workflows.training.rl_loss import (
    RLLossName,
    RLUpdate,
    TinkerRLLoss,
    TrainingExample as TrainingExample,
    requires_rollout_provenance,
)
from tinker_workflows.training.supervised_loss import SupervisedLossName, SupervisedUpdate, TinkerSupervisedLoss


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


@dataclass(frozen=True)
class Rollout:
    tokens: list[int]
    logprobs: list[float]
    stop_reason: str
    sequence_id: str | None = None


@dataclass(frozen=True)
class UpdateResult:
    policy: PolicyRef
    loss: float


AfterLoss = Callable[[float, Mapping[str, float]], Awaitable[None]]


class PolicySampler(Protocol):
    async def sample(
        self, policy: PolicyRef, prompts: Sequence[list[int]], *, count: int, parameters: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        """Draw `count` completions per prompt and return groups in prompt order."""
        ...


class TrainablePolicy(PolicySampler, Protocol):
    @property
    def current_policy(self) -> PolicyRef: ...

    async def save_checkpoint(self, name: str) -> str: ...


UpdateRequest = TypeVar("UpdateRequest", contravariant=True)


class TrainingBackend(TrainablePolicy, Protocol[UpdateRequest]):
    async def update(self, request: UpdateRequest, *, after_loss: AfterLoss | None = None) -> UpdateResult: ...


class RLBackend(TrainingBackend[RLUpdate], Protocol):
    @property
    def default_rl_loss(self) -> RLLossName: ...


class FixedPolicySampler(PolicySampler, Protocol):
    @property
    def policy(self) -> PolicyRef: ...

    def open(self) -> AbstractAsyncContextManager[FixedPolicySampler]: ...


class ManagedTrainingBackend(TrainingBackend[UpdateRequest], Protocol[UpdateRequest]):
    def open(self) -> AbstractAsyncContextManager[TrainingBackend[UpdateRequest]]: ...

    def checkpoint_sampler(self, path: str) -> FixedPolicySampler: ...


async def _sample_rollouts(
    client: tinker.SamplingClient,
    semaphore: asyncio.Semaphore,
    prompts: Sequence[list[int]],
    count: int,
    parameters: SamplingParams,
) -> list[tuple[Rollout, ...]]:
    sampling = tinker.SamplingParams(
        max_tokens=parameters.max_tokens, temperature=parameters.temperature,
        stop=list(parameters.stop_tokens) or None, seed=parameters.seed,
    )

    async def sample_prompt(prompt: list[int]) -> tuple[Rollout, ...]:
        async with semaphore:
            response = await client.sample(
                prompt=tinker.ModelInput.from_ints(prompt), num_samples=count, sampling_params=sampling,
            )
        rollouts = []
        for sequence in response.sequences:
            if sequence.logprobs is None:
                raise ValueError("Tinker returned a rollout without sampling logprobs.")
            rollouts.append(Rollout(sequence.tokens, sequence.logprobs, sequence.stop_reason, sequence.sequence_id))
        return tuple(rollouts)

    return await asyncio.gather(*(sample_prompt(prompt) for prompt in prompts))


class TinkerSamplingBackend:
    """Configure a fixed Tinker model or checkpoint and open it for sampling."""

    def __init__(
        self, *, base_model: str | None = None, model_path: str | None = None, concurrency: int = 16,
    ) -> None:
        if (base_model is None) == (model_path is None):
            raise ValueError("Specify exactly one base model or checkpoint path.")
        if concurrency < 1:
            raise ValueError("Concurrency must be positive.")
        self.base_model = base_model
        self.model_path = model_path
        self.concurrency = concurrency
        self.policy = PolicyRef(0)
        self._client: tinker.SamplingClient | None = None
        self._sampling_semaphore = asyncio.Semaphore(concurrency)
        self._is_open = False

    @asynccontextmanager
    async def open(self) -> AsyncIterator[TinkerSamplingBackend]:
        if self._is_open:
            raise RuntimeError("The sampler is already open.")
        self._is_open = True
        try:
            with tinker.ServiceClient() as service:
                self._sampling_semaphore = asyncio.Semaphore(self.concurrency)
                self._client = await service.create_sampling_client(base_model=self.base_model, model_path=self.model_path)
                yield self
        finally:
            self._client = None
            self._is_open = False

    async def sample(
        self, policy: PolicyRef, prompts: Sequence[list[int]], *, count: int, parameters: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        if self._client is None:
            raise RuntimeError("Open the sampler before sampling.")
        if policy != self.policy:
            raise ValueError("This sampler is bound to a single policy.")
        return await _sample_rollouts(self._client, self._sampling_semaphore, prompts, count, parameters)


class TinkerLoRABackend:
    """Configure and open a trainable Tinker policy for RL or supervised updates."""

    def __init__(self, config: TinkerLoRABackendConfig) -> None:
        self.config = config
        self._client: tinker.TrainingClient | None = None
        self._sampler: tinker.SamplingClient | None = None
        self._sampling_semaphore = asyncio.Semaphore(config.concurrency)
        self._policy = PolicyRef(0)
        self._is_open = False

    @asynccontextmanager
    async def open(self) -> AsyncIterator[TinkerLoRABackend]:
        if self._is_open:
            raise RuntimeError("The backend is already open.")
        self._is_open = True
        config = self.config
        try:
            with tinker.ServiceClient() as service:
                client = await service.create_lora_training_client(
                    base_model=config.model, rank=config.rank, seed=config.seed,
                    train_mlp="mlp" in config.targets, train_attn="attn" in config.targets,
                    train_unembed="unembed" in config.targets, optimizer=config.optimizer.algorithm,
                )
                self._sampler = await client.save_weights_and_get_sampling_client(
                    record_stability_info=requires_rollout_provenance(config.loss),
                )
                self._client = client
                self._sampling_semaphore = asyncio.Semaphore(config.concurrency)
                self._policy = PolicyRef(0)
                yield self
        finally:
            self._client = None
            self._sampler = None
            self._is_open = False

    @property
    def current_policy(self) -> PolicyRef:
        return self._policy

    @property
    def default_rl_loss(self) -> RLLossName:
        return self.config.loss

    def checkpoint_sampler(self, path: str) -> TinkerSamplingBackend:
        return TinkerSamplingBackend(model_path=path, concurrency=self.config.concurrency)

    async def sample(
        self, policy: PolicyRef, prompts: Sequence[list[int]], *, count: int, parameters: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        if self._sampler is None:
            raise RuntimeError("Open the backend before sampling.")
        if policy != self._policy:
            raise ValueError("This backend only samples from its current policy.")
        return await _sample_rollouts(self._sampler, self._sampling_semaphore, prompts, count, parameters)

    async def update(
        self, request: RLUpdate | SupervisedUpdate, *, after_loss: AfterLoss | None = None,
    ) -> UpdateResult:
        client = self._client
        if client is None:
            raise RuntimeError("Open the backend before updating.")
        loss_weight = request.loss_weight
        if loss_weight <= 0:
            raise ValueError("An update needs a positive total loss weight.")

        loss_name: RLLossName | SupervisedLossName
        if isinstance(request, RLUpdate):
            objective = TinkerRLLoss(request.loss)
            if objective.requires_rollout_provenance and not requires_rollout_provenance(self.config.loss):
                raise ValueError("Open the Tinker backend with this loss to record rollout provenance before sampling.")
            loss_name = objective.name
            datums = [
                objective.pack_training_datum(example.prompt, example.rollout, example.advantages)
                for example in request.examples
            ]
        else:
            supervised = TinkerSupervisedLoss(request.loss)
            loss_name = supervised.name
            datums = [supervised.pack_training_datum(example) for example in request.examples]

        result = await client.forward_backward(datums, loss_fn=loss_name)
        loss = float(result.metrics["loss:sum"]) / loss_weight
        if after_loss is not None:
            await after_loss(loss, dict(result.metrics))
        await client.optim_step(self.config.optimizer.params)
        self._sampler = await client.save_weights_and_get_sampling_client(
            record_stability_info=requires_rollout_provenance(self.config.loss),
        )
        self._policy = PolicyRef(self._policy.version + 1)
        return UpdateResult(self._policy, loss)

    async def save_checkpoint(self, name: str) -> str:
        if self._client is None:
            raise RuntimeError("Open the backend before saving a checkpoint.")
        weights = await self._client.save_weights_for_sampler(name)
        return weights.path
