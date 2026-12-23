"""Arithmetic-extension run configuration and calibrated question groups."""

from dataclasses import dataclass, replace

from tinker_workflows.data.benchmarks import load_benchmark
from tinker_workflows.data.problem import FreeResponseProblem
from ..compute_matching.configs import ProbeConfig

from .problems import extend_arithmetic


@dataclass(frozen=True, kw_only=True)
class ArithmeticConfig(ProbeConfig):
    l1_ids: tuple[int, ...]
    l5_ids: tuple[int, ...]
    hmmt_ids: tuple[int, ...]
    short_operations: int
    long_operations: int


def load_groups(config: ArithmeticConfig) -> list[tuple[str, int, FreeResponseProblem]]:
    """Load the calibrated problem groups."""
    math = {row.eval_index: row for row in load_benchmark("math500") if isinstance(row, FreeResponseProblem)}
    hmmt = {
        row.eval_index + 7000: replace(row, eval_index=row.eval_index + 7000)
        for row in load_benchmark("hmmt_feb2026") if isinstance(row, FreeResponseProblem)
    }
    groups = [("L1", 0, math[index]) for index in config.l1_ids]
    for label, operations in (("Short", config.short_operations), ("Long", config.long_operations)):
        groups.extend((label, operations, extend_arithmetic(math[index], operations)) for index in config.l1_ids)
    groups.extend(("L5", 0, math[index]) for index in config.l5_ids)
    groups.extend(("HMMT", 0, hmmt[index]) for index in config.hmmt_ids)
    return groups
