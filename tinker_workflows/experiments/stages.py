"""Typed execution stages for multi-step experiments."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import JsonValue

from .manifest import write_manifest
from .results import Result, save_results

Input = TypeVar("Input")


@dataclass(frozen=True)
class ExperimentStage(Generic[Input, Result]):
    name: str
    result_type: type[Result]
    execute: Callable[[Input, int], Awaitable[Sequence[Result]]]
    resources: Callable[[], AbstractAsyncContextManager[None]] = nullcontext

    async def run(
        self, inputs: Input, output: Path, *, seed: int, configuration: Mapping[str, JsonValue],
    ) -> list[Result]:
        """Run the stage and publish its complete, validated output."""
        async with self.resources():
            records = await self.execute(inputs, seed)
        results = save_results(output, self.result_type, records)
        write_manifest(output, self.name, self.result_type, seed=seed, configuration=configuration)
        return results
