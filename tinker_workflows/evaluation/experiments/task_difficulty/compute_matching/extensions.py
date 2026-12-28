"""Problem extensions select ordered rows of question IDs and define what K means."""
from typing import Protocol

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
