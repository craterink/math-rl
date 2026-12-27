"""Reproducible experiments with optional saved prerequisite stages."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Generic, cast

from pydantic import JsonValue
from typing_extensions import TypeVar

from .results import Result, load_results
from .stages import ExperimentStage, Input


PreparedInput = TypeVar("PreparedInput", default=Input)


class Prequels:
    """Load typed outputs of earlier stages and track their sources for this run."""

    def __init__(self) -> None:
        self.sources: list[JsonValue] = []

    def load(self, stage: ExperimentStage[Input, Result], path: Path) -> list[Result]:
        rows = load_results(path, stage.result_type)
        self.sources.append({"stage": stage.name, "path": str(path)})
        return rows


class ReproducibleExperiment(Generic[Input, Result, PreparedInput], ABC):
    name: str
    result_type: type[Result]

    def load_prequels(self, inputs: Input, prequels: Prequels) -> PreparedInput:
        """Override when execute needs saved stage results alongside the run settings."""
        return cast(PreparedInput, inputs)

    @abstractmethod
    async def execute(self, inputs: PreparedInput, seed: int) -> Sequence[Result]: ...

    async def run(
        self, inputs: Input, output: Path, *, seed: int, configuration: Mapping[str, JsonValue],
        artifacts_dir: Path | None = None,
    ) -> list[Result]:
        prequels = Prequels()
        prepared = self.load_prequels(inputs, prequels)
        if prequels.sources:
            configuration = {**configuration, "prequels": prequels.sources}
        stage = ExperimentStage(self.name, self.result_type, self.execute)
        results = await stage.run(prepared, output, seed=seed, configuration=configuration)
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
