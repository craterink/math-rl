"""Managed sampling of a fixed Hugging Face model or existing Modal checkpoint."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from ..backend import FixedPolicySampler, PolicyRef, Rollout, SamplingParams
from .checkpoints import ROOT, VOLUME, Checkpoint

if TYPE_CHECKING:
    from .worker import SamplingWorker


class ModalSamplingBackend(FixedPolicySampler):
    def __init__(self, worker: SamplingWorker, model: str):
        self._worker = worker
        self.model = model

    @property
    def policy(self) -> PolicyRef:
        return PolicyRef(0)

    async def sample(
        self, policy: PolicyRef, prompts: Sequence[list[int]], *, count: int, parameters: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        if policy != self.policy:
            raise ValueError("This sampler is bound to a single policy.")
        return await self._worker.sample.remote.aio(list(prompts), count, parameters)


@dataclass(frozen=True)
class ModalManagedBackend:
    source: str | Checkpoint
    concurrency: int = 16
    gpu: str = "L40S"

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("Concurrency must be positive.")
        if isinstance(self.source, str) and (not self.source or "://" in self.source):
            raise ValueError("Expected a Hugging Face model ID. Use model_path for a Modal checkpoint.")

    @classmethod
    def sampling(
        cls, *, base_model: str | None = None, model_path: str | None = None, concurrency: int = 16, gpu: str = "L40S",
    ) -> ModalManagedBackend:
        if (base_model is None) == (model_path is None):
            raise ValueError("Specify exactly one base model or checkpoint path.")
        source = Checkpoint.parse(model_path) if model_path is not None else base_model
        assert source is not None
        return cls(source, concurrency, gpu)

    @asynccontextmanager
    async def open(self) -> AsyncIterator[ModalSamplingBackend]:
        from modal import Cls, Volume
        from .worker import SamplingWorker, app

        source = self.source
        volumes = {}
        if isinstance(source, Checkpoint):
            volumes[str(ROOT)] = Volume.from_name(VOLUME).with_mount_options(read_only=True)
            source = source.uri

        async with app.run.aio():
            factory = cast(Cls, SamplingWorker).with_options(gpu=self.gpu, volumes=volumes)
            worker = cast(SamplingWorker, factory(source=source, batch_size=self.concurrency))
            yield ModalSamplingBackend(worker, await worker.model_id.remote.aio())
