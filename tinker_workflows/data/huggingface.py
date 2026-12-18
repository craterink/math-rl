"""Load a single pinned split rather than a dictionary of splits."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast


def load_rows(
    path: str, config: str | None = None, *, split: str, revision: str,
) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    return cast(Iterable[dict[str, Any]], load_dataset(path, config, split=split, revision=revision))
