"""Problem extensions select ordered rows of question IDs and define what K means."""
import re
from random import Random
from typing import Protocol

from tinker_workflows.data.benchmarks import load_benchmark
from tinker_workflows.data.problem import FreeResponseProblem

from ..arithmetic_extension.problems import extend_arithmetic

# Both MATH extensions start from these twelve integer-answer questions.
L1_ANCHORS = (404, 79, 172, 187, 374, 262, 449, 457, 387, 474, 148, 447)
PanelRow = list[int]  # The first question is the unmodified baseline.


class ProblemExtension(Protocol):
    baseline: str
    original_size: int
    pilot_sizes: tuple[int, ...]

    def build_panel(self, seed: int) -> list[PanelRow]: ...

    def extend(self, row: PanelRow, k: int) -> FreeResponseProblem: ...


class ArithmeticExtension:
    """L1 + K appends K arithmetic updates to one question."""
    baseline = "L1"
    original_size = 0
    pilot_sizes = (6, 20, 48, 120, 180, 240)

    def __init__(self, sources: dict[int, FreeResponseProblem]):
        self.sources = sources

    def build_panel(self, seed: int) -> list[PanelRow]:
        return [[anchor] for anchor in L1_ANCHORS]

    def extend(self, row: PanelRow, k: int) -> FreeResponseProblem:
        return extend_arithmetic(self.sources[row[0]], k)


def math_sources() -> dict[int, FreeResponseProblem]:
    return {p.eval_index: p for p in load_benchmark("math500", level=1)
            if isinstance(p, FreeResponseProblem) and re.fullmatch(r"[+-]?\d+", p.gold_answer.strip())}


class MathComposition:
    """L1 × K sums the first K questions of an ordered row."""
    baseline = "L1"
    original_size = 1
    pilot_sizes = tuple(range(1, 13))

    def __init__(self, sources: dict[int, FreeResponseProblem]):
        self.sources = sources

    def build_panel(self, seed: int) -> list[PanelRow]:
        return self._rows(L1_ANCHORS, seed)

    def _rows(self, anchors: tuple[int, ...], seed: int) -> list[PanelRow]:
        extras = sorted(set(self.sources) - set(anchors))
        rng = Random(seed)
        return [[anchor, *rng.sample(extras, max(self.pilot_sizes) - 1)] for anchor in anchors]

    def extend(self, row: PanelRow, k: int) -> FreeResponseProblem:
        if not 1 <= k <= len(row):
            raise ValueError("Composition size must fit the saved row")
        return compose([self.sources[index] for index in row[:k]])


def compose(sources: list[FreeResponseProblem]) -> FreeResponseProblem:
    if not sources:
        raise ValueError("Expected at least one source problem")
    if len({row.eval_index for row in sources}) != len(sources):
        raise ValueError("A composition cannot repeat a source problem")
    if len(sources) == 1:
        return sources[0]
    introduction = ("Solve each of the following independent math problems. Each has an integer numerical answer. "
                    "Return the sum of all their numerical answers.")
    questions = "\n\n".join(f"Problem {i}: {row.question}" for i, row in enumerate(sources, 1))
    gold = sum(int(row.gold_answer) for row in sources)
    return FreeResponseProblem(
        eval_index=sources[0].eval_index, question=f"{introduction}\n\n{questions}\n\nWhat is the sum? Box only that final sum.",
        gold_answer=str(gold), extra_fields={"component_ids": [row.eval_index for row in sources]},
    )
