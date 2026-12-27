"""Default question selection shared across difficulty experiments."""

from tinker_workflows.data.selection import BenchmarkSelection

HMMT_INDEX_OFFSET = 7000

DEFAULT_PANEL = (
    *(BenchmarkSelection("math500", f"L{level}", level=level, sample_size=25) for level in range(1, 6)),
    BenchmarkSelection("aime2026", "AIME", index_offset=6000),
    BenchmarkSelection("hmmt_feb2026", "HMMT", index_offset=HMMT_INDEX_OFFSET),
)
