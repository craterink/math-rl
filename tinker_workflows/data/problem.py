from __future__ import annotations

from typing import TypedDict, cast

from math_verify import parse, verify


class _RequiredProblemFields(TypedDict):
    eval_index: int
    question: str


class ProblemBase(_RequiredProblemFields, total=False):
    source_id: str
    level: int | None
    subject: str
    explanation: str
    group_id: str
    cohort: str


class FreeResponseProblem(ProblemBase):
    gold_answer: str


class MCProblem(ProblemBase):
    choices: list[str]
    correct_choice_index: int


Problem = FreeResponseProblem | MCProblem
ParsedAnswer = str | int | None


def matches_math(answer: str | None, gold: str) -> bool:
    return bool(answer is not None and verify(parse(f"${gold}$"), parse(f"${answer}$")))


def grade_problem(problem: Problem, answer: ParsedAnswer) -> bool:
    """Grade a canonical answer independently of its response format."""
    if "choices" in problem:
        return type(answer) is int and answer == problem["correct_choice_index"]
    return isinstance(answer, str) and matches_math(answer, problem["gold_answer"])



def choice_index(problem: MCProblem) -> int:
    """Validate the canonical options and correct position."""
    choices = problem["choices"]
    index = problem["correct_choice_index"]
    if (not isinstance(choices, list) or len(choices) < 2
            or any(not isinstance(c, str) or not c.strip() for c in choices)
            or type(index) is not int or not 0 <= index < len(choices)):
        raise ValueError("Expected at least two nonempty choices and a valid correct_choice_index")
    return index


def permute_choices(problem: MCProblem, order: list[int]) -> MCProblem:
    """Reorder options and move the answer with its original position."""
    index = choice_index(problem)
    choices = problem["choices"]
    if sorted(order) != list(range(len(choices))):
        raise ValueError("Expected a permutation of the choice indices")
    result = problem.copy()
    result["choices"] = [choices[i] for i in order]
    result["correct_choice_index"] = order.index(index)
    return result

def parse_problem(value: object) -> Problem:
    """Validate and return a canonical free-response or multiple-choice row."""
    if not isinstance(value, dict):
        raise ValueError("Every problem must be an object.")
    if type(value.get("eval_index")) is not int:
        raise ValueError("Every problem needs an integer eval_index.")
    if not isinstance(value.get("question"), str) or not value["question"].strip():
        raise ValueError("Every problem needs a nonempty question.")
    if "explanation" in value and not isinstance(value["explanation"], str):
        raise ValueError("A problem explanation must be a string.")
    if "group_id" in value and (not isinstance(value["group_id"], str) or not value["group_id"].strip()):
        raise ValueError("A group_id must be a nonempty string.")
    if "choices" in value or "correct_choice_index" in value:
        if "choices" not in value or "correct_choice_index" not in value:
            raise ValueError("Multiple-choice rows require choices and correct_choice_index.")
        if any(key in value for key in ("gold_answer", "choice_labels", "choice_style")):
            raise ValueError("Multiple-choice data must use canonical choices and an answer index.")
        problem = cast(MCProblem, value)
        choice_index(problem)
        return problem
    if not isinstance(value.get("gold_answer"), str) or not value["gold_answer"].strip():
        raise ValueError("Free-response rows require a nonempty gold_answer.")
    return cast(FreeResponseProblem, value)
