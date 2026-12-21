"""The single-stage entry point for reproducible experiments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager, nullcontext
from pathlib import Path
from typing import Generic

from pydantic import JsonValue

from .results import Result, load_results
from .stages import ExperimentStage, Input


class ReproducibleExperiment(Generic[Input, Result], ABC):
    name: str
    result_type: type[Result]

    @abstractmethod
    async def execute(self, inputs: Input, seed: int) -> Sequence[Result]: ...

    def resources(self) -> AbstractAsyncContextManager[None]:
        """Optionally open resources for the duration of the stage."""
        return nullcontext()

    async def run(
        self, inputs: Input, output: Path, *, seed: int, configuration: Mapping[str, JsonValue],
        artifacts_dir: Path | None = None,
    ) -> list[Result]:
        stage = ExperimentStage(self.name, self.result_type, self.execute, self.resources)
        results = await stage.run(inputs, output, seed=seed, configuration=configuration)
        if artifacts_dir is not None:
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            self.generate_artifacts(results, artifacts_dir)
        return results

    @classmethod
    def generate_artifacts(cls, results: list[Result], output_dir: Path) -> None:
        """Optionally render artifacts using completed, validated records."""

    @classmethod
    def generate_artifacts_from_file(cls, output: Path, artifacts_dir: Path) -> None:
        results = load_results(output, cls.result_type)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        cls.generate_artifacts(results, artifacts_dir)
