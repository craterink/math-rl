"""The single-stage entry point for reproducible experiments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Generic

from pydantic import JsonValue

from .results import Result
from .stages import ExperimentStage, Input


class ReproducibleExperiment(Generic[Input, Result], ABC):
    name: str
    result_type: type[Result]

    @abstractmethod
    async def execute(self, inputs: Input, seed: int) -> Sequence[Result]: ...

    async def run(
        self, inputs: Input, output: Path, *, seed: int, configuration: Mapping[str, JsonValue],
    ) -> list[Result]:
        stage = ExperimentStage(self.name, self.result_type, self.execute)
        return await stage.run(inputs, output, seed=seed, configuration=configuration)
