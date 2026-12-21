"""Expose the resident Modal policy through the existing training contracts."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar
from uuid import uuid4

from ..backend import AfterLoss, FixedPolicySampler, PolicyRef, Rollout, SamplingParams, UpdateResult
from ..configs import ModalLoRABackendConfig
from ..rl_loss import RLLossName, RLUpdate
from ..supervised_loss import SupervisedUpdate
from .checkpoints import Checkpoint

if TYPE_CHECKING:
    from .worker import PolicyWorker


class _Policy:
    def __init__(self, worker: PolicyWorker, model: str):
        self._worker = worker
        self.model = model
        self._revision = PolicyRef(0)

    async def sample(
        self, policy: PolicyRef, prompts: Sequence[list[int]], *, count: int, parameters: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        if policy != self._revision:
            raise ValueError("Stale policy revision.")
        return await self._worker.sample.remote.aio(policy.version, list(prompts), count, parameters)


class ModalSamplingBackend(_Policy, FixedPolicySampler):
    @property
    def policy(self) -> PolicyRef:
        return self._revision


class ModalLoRABackend(_Policy):
    def __init__(self, worker: PolicyWorker, model: str, loss: RLLossName):
        super().__init__(worker, model)
        self.default_rl_loss: RLLossName = loss

    @property
    def current_policy(self) -> PolicyRef:
        return self._revision

    async def save_checkpoint(self, name: str) -> str:
        return await self._worker.save.remote.aio(self._revision.version, name)

    async def update(
        self, request: RLUpdate | SupervisedUpdate, *, after_loss: AfterLoss | None = None,
    ) -> UpdateResult:
        weight = request.loss_weight
        if weight <= 0:
            raise ValueError("An update needs a positive total loss weight.")
        if request.loss == "stable_reinforce":
            raise ValueError("stable_reinforce requires Tinker sampler provenance.")
        version = self._revision.version
        metrics = await self._worker.backward.remote.aio(version, request)
        try:
            loss = metrics["loss:sum"] / weight
            if after_loss is not None:
                await after_loss(loss, metrics)
        except BaseException:
            await self._worker.finish.remote.aio(version, False)
            raise
        self._revision = PolicyRef(await self._worker.finish.remote.aio(version, True))
        return UpdateResult(self._revision, loss)


Backend = TypeVar("Backend", covariant=True)


@dataclass(frozen=True)
class ModalManagedBackend(Generic[Backend]):
    _source: str | Checkpoint | ModalLoRABackendConfig
    _connect: Callable[[PolicyWorker, str], Backend]
    concurrency: int
    gpu: str

    @staticmethod
    def sampling(
        *, base_model: str | None = None, model_path: str | None = None, concurrency: int = 16, gpu: str = "L40S",
    ) -> ModalManagedBackend[ModalSamplingBackend]:
        if (base_model is None) == (model_path is None):
            raise ValueError("Specify exactly one base model or checkpoint path.")
        if concurrency < 1:
            raise ValueError("Concurrency must be positive.")
        source = Checkpoint.parse(model_path) if model_path is not None else base_model
        assert source is not None
        return ModalManagedBackend(source, ModalSamplingBackend, concurrency, gpu)

    @staticmethod
    def lora(config: ModalLoRABackendConfig, *, gpu: str = "L40S") -> ModalManagedBackend[ModalLoRABackend]:
        return ModalManagedBackend(
            config, lambda worker, model: ModalLoRABackend(worker, model, config.loss), config.concurrency, gpu,
        )

    def checkpoint_sampler(self, path: str) -> ModalManagedBackend[ModalSamplingBackend]:
        return self.sampling(model_path=path, concurrency=self.concurrency, gpu=self.gpu)

    @asynccontextmanager
    async def open(self) -> AsyncIterator[Backend]:
        from typing import cast
        from modal import Cls
        from .worker import PolicyWorker, app

        async with app.run.aio():
            factory = cast(Cls, PolicyWorker).with_options(gpu=self.gpu)
            worker = cast(PolicyWorker, factory(run_id=uuid4().hex))
            model = await worker.initialize.remote.aio(self._source, self.concurrency)
            yield self._connect(worker, model)
