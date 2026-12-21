"""Typed JSONL records for experiment outputs and intermediate results."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias, TypeVar

from pydantic import BaseModel, ConfigDict

CaseId: TypeAlias = int | str


class ExperimentResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False, revalidate_instances="always")

    case_id: CaseId


Result = TypeVar("Result", bound=ExperimentResult)


def load_results(path: Path, result_type: type[Result]) -> list[Result]:
    """Validate a JSONL result file against the experiment's declared schema."""
    with path.open(encoding="utf-8") as stream:
        results = [result_type.model_validate_json(line) for line in stream if line.strip()]
    if len({result.case_id for result in results}) != len(results):
        raise ValueError(f"Duplicate case IDs in {path}")
    return results
