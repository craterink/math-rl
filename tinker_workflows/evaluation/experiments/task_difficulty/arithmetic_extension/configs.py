"""Arithmetic-extension run configuration and calibrated question groups."""

from dataclasses import dataclass, replace

from tinker_workflows.data.benchmarks import load_benchmark
from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.model_registry import ThinkingEffort

from ..panel import HMMT_INDEX_OFFSET
from .calibration import CalibrationResult
from .problems import extend_arithmetic


@dataclass(frozen=True, kw_only=True)
class ArithmeticConfig:
    model: str = "inkling"
    thinking_effort: ThinkingEffort = "low"
    temperature: float = 1.0
    reasoning_budget: int = 8192
    answer_budget: int = 128
    answer_prefix: str = r"\boxed{"
    draws: int = 6
    seed: int = 94
    concurrency: int = 32
    budgets: tuple[int, ...] = (0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


@dataclass(frozen=True)
class ArithmeticInputs:
    config: ArithmeticConfig
    calibration: CalibrationResult


def build_arithmetic_probe_groups(calibration: CalibrationResult) -> list[tuple[str, int, FreeResponseProblem]]:
    """Build the original L1, short and long L1 extensions, L5, and HMMT groups."""
    math_by_id = {
        row.eval_index: row for row in load_benchmark("math500") if isinstance(row, FreeResponseProblem)
    }
    hmmt_by_id = {}
    for row in load_benchmark("hmmt_feb2026"):
        if isinstance(row, FreeResponseProblem):
            panel_id = row.eval_index + HMMT_INDEX_OFFSET
            hmmt_by_id[panel_id] = replace(row, eval_index=panel_id)

    l1_problems = [math_by_id[index] for index in calibration.l1_ids]
    groups = [("L1", 0, problem) for problem in l1_problems]
    for label, operations in (("Short", calibration.short_operations), ("Long", calibration.long_operations)):
        groups.extend((label, operations, extend_arithmetic(problem, operations)) for problem in l1_problems)
    groups.extend(("L5", 0, math_by_id[index]) for index in calibration.l5_ids)
    groups.extend(("HMMT", 0, hmmt_by_id[index]) for index in calibration.hmmt_ids)
    return groups
