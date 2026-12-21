"""Record reproducible metadata for a completed experiment stage."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from pydantic import JsonValue

from .results import Result


def write_manifest(
    output: Path, stage: str, result_type: type[Result], *, seed: int, configuration: Mapping[str, JsonValue],
) -> None:
    """Record the stage's configuration and result schema alongside its output."""
    output.parent.mkdir(parents=True, exist_ok=True)
    path = output.with_suffix(output.suffix + ".manifest.json")
    manifest = {
        "stage": stage,
        "seed": seed,
        "configuration": dict(configuration),
        "result_schema": result_type.model_json_schema(),
    }
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
