from __future__ import annotations

from typing import TypedDict


class _ProblemFields(TypedDict):
    eval_index: int
    question: str
    gold_answer: str


class Problem(_ProblemFields, total=False):
    source_id: str
    level: int | None
    subject: str
    explanation: str
    pair: str
    cohort: str
    choices: list[str]
    choice_labels: str
    choice_style: str


def choice_index(problem: Problem) -> int:
    """Resolve the native gold label without relying on unique option text."""
    choices = problem.get("choices")
    labels = problem.get("choice_labels", "")
    gold = problem["gold_answer"]
    if (not isinstance(choices, list) or len(choices) < 2
            or any(not isinstance(c, str) or not c.strip() for c in choices)
            or not isinstance(labels, str) or len(labels) != len(choices)
            or len(set(labels)) != len(labels) or any(c.isspace() for c in labels)
            or len(gold) != 1 or gold not in labels):
        raise ValueError("Expected one unique label per choice and a valid gold label")
    return labels.index(gold)


def permute_choices(problem: Problem, order: list[int]) -> Problem:
    """Reorder options and move the answer with its original position."""
    if "choices" not in problem or "choice_labels" not in problem:
        raise ValueError("Only structured choices can be permuted")
    index = choice_index(problem)
    choices = problem["choices"]
    if sorted(order) != list(range(len(choices))):
        raise ValueError("Expected a permutation of the choice indices")
    result = problem.copy()
    result["choices"] = [choices[i] for i in order]
    result["gold_answer"] = problem["choice_labels"][order.index(index)]
    return result
