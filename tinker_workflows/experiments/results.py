"""Typed JSONL records for experiment outputs and intermediate results."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

from pydantic import BaseModel, ConfigDict


class ExperimentResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False, revalidate_instances="always")


Result = TypeVar("Result", bound=ExperimentResult)


def load_results(path: Path, result_type: type[Result]) -> list[Result]:
    """Validate a JSONL result file against the experiment's declared schema."""
    with path.open(encoding="utf-8") as stream:
        return [result_type.model_validate_json(line) for line in stream if line.strip()]


def save_results(path: Path, result_type: type[Result], records: Iterable[Result]) -> list[Result]:
    """Validate and publish the complete results of a stage."""
    results = [result_type.model_validate(record) for record in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8") as stream:
            for result in results:
                stream.write(result.model_dump_json() + "\n")
        temporary.replace(path)
    return results
