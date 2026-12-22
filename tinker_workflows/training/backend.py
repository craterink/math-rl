"""Batch sampling and policy updates for an RL training run."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

import tinker

from tinker_workflows.evaluation.observations import Rollout as Rollout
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
    top_p: float = 1.0
    top_k: int = -1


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

    async def sample_one(self, prompt: list[int], parameters: SamplingParams) -> Rollout:
        """Draw one completion for one prompt from the fixed policy."""
        (group,) = await self.sample(self.policy, [prompt], count=1, parameters=parameters)
        (rollout,) = group
        return rollout


Backend = TypeVar("Backend", covariant=True)


class ManagedBackend(Protocol[Backend]):
    def open(self) -> AbstractAsyncContextManager[Backend]: ...


class ManagedTrainingBackend(ManagedBackend[TrainingBackend[UpdateRequest]], Protocol[UpdateRequest]):
    def checkpoint_sampler(self, path: str) -> ManagedBackend[FixedPolicySampler]: ...


class TinkerSamplingBackend(FixedPolicySampler):
    """Sample one fixed Tinker model or checkpoint."""

    def __init__(
        self, client: tinker.SamplingClient, semaphore: asyncio.Semaphore, policy: PolicyRef = PolicyRef(0),
    ) -> None:
        self._client = client
        self._sampling_semaphore = semaphore
        self._policy = policy

    @property
    def policy(self) -> PolicyRef:
        return self._policy

    async def sample(
        self, policy: PolicyRef, prompts: Sequence[list[int]], *, count: int, parameters: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        if policy != self.policy:
            raise ValueError("This sampler is bound to a single policy.")
        sampler = self._client
        sampling = tinker.SamplingParams(
            max_tokens=parameters.max_tokens, temperature=parameters.temperature,
            top_p=parameters.top_p, top_k=parameters.top_k,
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


class TinkerLoRABackend:
    """Apply RL and supervised updates to the same Tinker policy."""

    def __init__(
        self, config: TinkerLoRABackendConfig, client: tinker.TrainingClient, sampler: tinker.SamplingClient,
    ) -> None:
        self._client = client
        self._sampler = sampler
        self._default_rl_loss: RLLossName = config.loss
        self._optimizer = config.optimizer.params
        self._sampling_semaphore = asyncio.Semaphore(config.concurrency)
        self._policy = PolicyRef(0)

    @property
    def current_policy(self) -> PolicyRef:
        return self._policy

    @property
    def default_rl_loss(self) -> RLLossName:
        return self._default_rl_loss

    async def sample(
        self, policy: PolicyRef, prompts: Sequence[list[int]], *, count: int, parameters: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        if policy != self._policy:
            raise ValueError("This backend only samples from its current policy.")
        sampler = TinkerSamplingBackend(self._sampler, self._sampling_semaphore, policy)
        return await sampler.sample(policy, prompts, count=count, parameters=parameters)

    async def update(
        self, request: RLUpdate | SupervisedUpdate, *, after_loss: AfterLoss | None = None,
    ) -> UpdateResult:
        loss_weight = request.loss_weight
        if loss_weight <= 0:
            raise ValueError("An update needs a positive total loss weight.")

        loss_name: RLLossName | SupervisedLossName
        if isinstance(request, RLUpdate):
            objective = TinkerRLLoss(request.loss)
            if objective.requires_rollout_provenance and not requires_rollout_provenance(self._default_rl_loss):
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
            record_stability_info=requires_rollout_provenance(self._default_rl_loss),
        )
        self._policy = PolicyRef(self._policy.version + 1)
        return UpdateResult(self._policy, loss)

    async def save_checkpoint(self, name: str) -> str:
        weights = await self._client.save_weights_for_sampler(name)
        return weights.path


@dataclass(frozen=True)
class TinkerManagedBackend(Generic[Backend]):
    """Create a live Tinker backend within a service session."""

    _connect: Callable[[tinker.ServiceClient], Awaitable[Backend]]
    concurrency: int

    @asynccontextmanager
    async def open(self) -> AsyncIterator[Backend]:
        with tinker.ServiceClient() as service:
            yield await self._connect(service)

    @staticmethod
    def sampling(
        *, base_model: str | None = None, model_path: str | None = None, concurrency: int = 16,
    ) -> TinkerManagedBackend[TinkerSamplingBackend]:
        if (base_model is None) == (model_path is None):
            raise ValueError("Specify exactly one base model or checkpoint path.")
        if concurrency < 1:
            raise ValueError("Concurrency must be positive.")

        async def connect(service: tinker.ServiceClient) -> TinkerSamplingBackend:
            client = await service.create_sampling_client(base_model=base_model, model_path=model_path)
            return TinkerSamplingBackend(client, asyncio.Semaphore(concurrency))

        return TinkerManagedBackend(connect, concurrency)

    @staticmethod
    def lora(config: TinkerLoRABackendConfig) -> TinkerManagedBackend[TinkerLoRABackend]:
        async def connect(service: tinker.ServiceClient) -> TinkerLoRABackend:
            client = await service.create_lora_training_client(
                base_model=config.model, rank=config.rank, seed=config.seed,
                train_mlp="mlp" in config.targets, train_attn="attn" in config.targets,
                train_unembed="unembed" in config.targets, optimizer=config.optimizer.algorithm,
            )
            sampler = await client.save_weights_and_get_sampling_client(
                record_stability_info=requires_rollout_provenance(config.loss),
            )
            return TinkerLoRABackend(config, client, sampler)

        return TinkerManagedBackend(connect, config.concurrency)

    def checkpoint_sampler(self, path: str) -> TinkerManagedBackend[TinkerSamplingBackend]:
        return TinkerManagedBackend.sampling(model_path=path, concurrency=self.concurrency)
