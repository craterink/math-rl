"""Batch sampling and policy updates for an RL training run."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol, TypeVar

import tinker

from tinker_workflows.training.configs import TinkerBackendConfig
from tinker_workflows.training.rl_loss import RLLossName, RLLoss, RLUpdate, TinkerRLLoss, TrainingExample as TrainingExample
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


class TinkerRLBackend:
    """Apply RL and supervised updates to the same Tinker policy."""

    def __init__(
        self, config: TinkerBackendConfig, client: tinker.TrainingClient, sampler: tinker.SamplingClient, loss: RLLoss,
    ) -> None:
        self._client = client
        self._sampler = sampler
        self._default_rl_loss = loss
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

    @property
    def default_rl_loss(self) -> RLLossName:
        return self._default_rl_loss.name

    async def sample(
        self, policy: PolicyRef, prompts: Sequence[list[int]], *, count: int, parameters: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        if policy != self._policy:
            raise ValueError("This backend only samples from its current policy.")
        sampler = self._sampler
        sampling = tinker.SamplingParams(
            max_tokens=parameters.max_tokens, temperature=parameters.temperature,
            stop=list(parameters.stop_tokens) or None, seed=parameters.seed,
        )

        async def sample_prompt(prompt: list[int]) -> tuple[Rollout, ...]:
            async with self._sampling_semaphore:
                response = await sampler.sample(
                    prompt=tinker.ModelInput.from_ints(prompt), num_samples=count, sampling_params=sampling,
                )
            rollouts = []
            for sequence in response.sequences:
                if sequence.logprobs is None:
                    raise ValueError("Tinker returned a rollout without sampling logprobs.")
                rollouts.append(Rollout(sequence.tokens, sequence.logprobs, sequence.stop_reason, sequence.sequence_id))
            return tuple(rollouts)

        return await asyncio.gather(*(sample_prompt(prompt) for prompt in prompts))

    async def update(
        self, request: RLUpdate | SupervisedUpdate, *, after_loss: AfterLoss | None = None,
    ) -> UpdateResult:
        loss_weight = request.loss_weight
        if loss_weight <= 0:
            raise ValueError("An update needs a positive total loss weight.")

        loss_name: RLLossName | SupervisedLossName
        if isinstance(request, RLUpdate):
            objective = self._default_rl_loss if request.loss == self._default_rl_loss.name else TinkerRLLoss(request.loss)
            if objective.requires_rollout_provenance and not self._default_rl_loss.requires_rollout_provenance:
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

        result = await self._client.forward_backward(datums, loss_fn=loss_name)
        loss = float(result.metrics["loss:sum"]) / loss_weight
        if after_loss is not None:
            await after_loss(loss, dict(result.metrics))
        await self._client.optim_step(self._optimizer)
        self._sampler = await self._client.save_weights_and_get_sampling_client(
            record_stability_info=self._default_rl_loss.requires_rollout_provenance,
        )
        self._policy = PolicyRef(self._policy.version + 1)
        return UpdateResult(self._policy, loss)

    async def save_checkpoint(self, name: str) -> str:
        weights = await self._client.save_weights_for_sampler(name)
        return weights.path
