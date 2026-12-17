"""Input checks for Tinker training data."""

from __future__ import annotations

from collections.abc import Sequence

import tinker


def validate_rollout_provenance(
    prompt: list[int],
    rollout: tinker.SampledSequence,
    advantages: Sequence[float],
    *,
    record_stability: bool,
) -> None:
    if record_stability and not rollout.sequence_id:
        raise ValueError("The selected loss requires recorded rollout provenance.")
