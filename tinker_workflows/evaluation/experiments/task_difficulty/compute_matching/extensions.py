"""Problem extensions select ordered rows of question IDs and define what K means."""
from abc import ABC, abstractmethod
from dataclasses import replace
import re
from random import Random
from typing import Protocol

from tinker_workflows.data.benchmarks import load_benchmark
from tinker_workflows.data.problem import FreeResponseProblem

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
        problem = self.sources[row[0]]
        if k < 0:
            raise ValueError("Operation count cannot be negative")
        if k == 0:
            return problem

        score = int(problem.gold_answer)
        # Seed by question so longer chains keep the same initial steps.
        rng = Random(31 * problem.eval_index)
        steps = []
        for index in range(k):
            amount = rng.randint(3, 19)
            if index % 5 == 2 and score < 500:
                steps.append("multiply by 2")
                score *= 2
            elif score > amount and index % 3 == 1:
                steps.append(f"subtract {amount}")
                score -= amount
            else:
                steps.append(f"add {amount}")
                score += amount

        question = (
            problem.question + "\nUse the result as a starting score. Apply these updates in order, "
            "each to the previous score. " + "; ".join(steps) + ". What is the final score? "
            "Box only that final score."
        )
        return replace(problem, question=question, gold_answer=str(score), explanation=None)


def math_sources() -> dict[int, FreeResponseProblem]:
    return {p.eval_index: p for p in load_benchmark("math500", level=1)
            if isinstance(p, FreeResponseProblem) and re.fullmatch(r"[+-]?\d+", p.gold_answer.strip())}


class Composition(ABC):
    """Composition sums the first K questions of an ordered row."""
    original_size = 1
    pilot_sizes = tuple(range(1, 13))

    def __init__(self, sources: dict[int, FreeResponseProblem]):
        self.sources = sources

    @abstractmethod
    def anchors(self, seed: int) -> tuple[int, ...]:
        raise NotImplementedError

    def build_panel(self, seed: int) -> list[PanelRow]:
        anchors = self.anchors(seed)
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


class MathComposition(Composition):
    baseline = "L1"

    def anchors(self, seed: int) -> tuple[int, ...]:
        return L1_ANCHORS


class GSM8KComposition(Composition):
    baseline = "GSM8K"

    def anchors(self, seed: int) -> tuple[int, ...]:
        return tuple(Random(seed).sample(sorted(self.sources), 12))


def gsm8k_sources() -> dict[int, FreeResponseProblem]:
    sources = {}
    # Strip thousands separators but keep integer answers as text until compose sums them.
    for row in load_benchmark("gsm8k"):
        if not isinstance(row, FreeResponseProblem) or row.eval_index == 1042:  # Incorrect reference calculation.
            continue
        gold = row.gold_answer.strip().replace(",", "")
        if re.fullmatch(r"[+-]?\d+", gold):
            sources[row.eval_index] = replace(row, gold_answer=gold)
    return sources


def load_extensions() -> dict[str, ProblemExtension]:
    math = math_sources()
    return {
        "l1_arithmetic": ArithmeticExtension(math),
        "l1_composition": MathComposition(math),
        "gsm8k_composition": GSM8KComposition(gsm8k_sources()),
    }
