"""Extend integer-answer math problems with a chain of easy arithmetic updates."""
from dataclasses import replace
from random import Random

from tinker_workflows.data.problem import FreeResponseProblem


def extend_arithmetic(problem: FreeResponseProblem, operations: int) -> FreeResponseProblem:
    """Apply a deterministic chain to the original answer and append its instructions."""
    if operations < 0:
        raise ValueError("Operation count cannot be negative")
    if operations == 0:
        return problem

    score = int(problem.gold_answer)
    rng = Random(31 * problem.eval_index)
    steps = []
    for index in range(operations):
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
