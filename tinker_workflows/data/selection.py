"""Select a reproducible panel of problems from one or more benchmarks."""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from .benchmarks import load_benchmark
from .problem import Problem


@dataclass(frozen=True)
class BenchmarkSelection:
    benchmark: str
    label: str
    split: str | None = None
    level: int | None = None
    subjects: tuple[str, ...] = ()
    sample_size: int | None = None
    index_offset: int = 0


def load_benchmark_panel(
    selections: Sequence[BenchmarkSelection], *, seed: int | None = None,
) -> Iterator[tuple[str, Problem]]:
    """Yield selections in order, using one RNG for all random subsamples."""
    rng = random.Random(seed)
    for selection in selections:
        rows = load_benchmark(
            selection.benchmark, split=selection.split, level=selection.level, subjects=selection.subjects,
        )
        if selection.sample_size is not None:
            rows = rng.sample(rows, selection.sample_size)
        for row in rows:
            yield selection.label, replace(row, eval_index=row.eval_index + selection.index_offset)
