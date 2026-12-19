"""Named few-shot presets and conversion from math problems to prompt messages."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from tinker_workflows.evaluation.formatting import BOXED, AnswerFormatter
from tinker_workflows.evaluation.rendering import Message, MessageRenderer
from tinker_workflows.evaluation.question_formatting import QuestionFormatter, MultipleChoiceQuestionFormatter

from .benchmarks import Problem, load_jsonl
from .problem import FreeResponseProblem

_STRAWBERRY = (
    FreeResponseProblem(
        eval_index=0,
        question="How many r's are in strawberry?",
        gold_answer="3",
        explanation=(
            "Let's spell the word out and number all the letters: 1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. "
            "We have r's at positions 3, 8, and 9."
        ),
    ),
)

# Wei et al., Table 20, from the pinned lm-evaluation-harness GSM8K CoT preset:
# https://github.com/EleutherAI/lm-evaluation-harness/blob/c0745fec3062328e0ab618f36334848cdf29900e/lm_eval/tasks/gsm8k/gsm8k-cot.yaml#L10
_GSM_DEFAULT = (
    FreeResponseProblem(
        eval_index=0,
        question=(
            "There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
            "After they are done, there will be 21 trees. How many trees did the grove workers "
            "plant today?"
        ),
        gold_answer="6",
        explanation=(
            "There are 15 trees originally. Then there were 21 trees after some more were planted. "
            "So there must have been 21 - 15 = 6."
        ),
    ),
    FreeResponseProblem(
        eval_index=1,
        question=(
            "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in "
            "the parking lot?"
        ),
        gold_answer="5",
        explanation="There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.",
    ),
    FreeResponseProblem(
        eval_index=2,
        question=(
            "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they "
            "have left in total?"
        ),
        gold_answer="39",
        explanation=(
            "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = "
            "74. After eating 35, they had 74 - 35 = 39."
        ),
    ),
    FreeResponseProblem(
        eval_index=3,
        question=(
            "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How "
            "many lollipops did Jason give to Denny?"
        ),
        gold_answer="8",
        explanation=(
            "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave "
            "Denny 20 - 12 = 8."
        ),
    ),
    FreeResponseProblem(
        eval_index=4,
        question=(
            "Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How "
            "many toys does he have now?"
        ),
        gold_answer="9",
        explanation=(
            "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 "
            "more toys. 5 + 4 = 9."
        ),
    ),
    FreeResponseProblem(
        eval_index=5,
        question=(
            "There were nine computers in the server room. Five more computers were installed each "
            "day, from monday to thursday. How many computers are now in the server room?"
        ),
        gold_answer="29",
        explanation=(
            "There were originally 9 computers. For each of 4 days, 5 more computers were added. So "
            "5 * 4 = 20 computers were added. 9 + 20 is 29."
        ),
    ),
    FreeResponseProblem(
        eval_index=6,
        question=(
            "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 "
            "more. How many golf balls did he have at the end of wednesday?"
        ),
        gold_answer="33",
        explanation=(
            "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. "
            "After losing 2 more, he had 35 - 2 = 33 golf balls."
        ),
    ),
    FreeResponseProblem(
        eval_index=7,
        question="Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        gold_answer="8",
        explanation=(
            "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she "
            "has 23 - 15 dollars left. 23 - 15 is 8."
        ),
    ),
)

_PRESETS: dict[str, tuple[Problem, ...]] = {
    "strawberry": _STRAWBERRY,
    "gsm-default": _GSM_DEFAULT,
}


def few_shot_from_problems(problems: Sequence[Problem], formatter: AnswerFormatter,
                           question_formatter: QuestionFormatter = MultipleChoiceQuestionFormatter()) -> list[Message]:
    """Render each question, optional explanation, and formatted gold answer."""
    messages: list[Message] = []
    renderer = MessageRenderer(formatter, question_formatter=question_formatter)
    for problem in problems:
        question = renderer.format_question(problem)
        messages.extend(renderer.render(question))
        answer = formatter.format_answer(question.expected_answer)
        if explanation := problem.get("explanation"):
            answer = explanation + formatter.answer_separator + answer
        messages.append({"role": "assistant", "content": answer})
    return messages


def load_few_shot(choice: str, directory: Path, formatter: AnswerFormatter = BOXED,
                  question_formatter: QuestionFormatter = MultipleChoiceQuestionFormatter()) -> list[Message]:
    """Resolve a preset, Problem JSONL file, or rendered-message JSON file."""
    if choice == "off":
        return []
    if choice == "default":
        choice = "strawberry"
    if choice in _PRESETS:
        return few_shot_from_problems(_PRESETS[choice], formatter, question_formatter)
    path = directory / choice
    if path.suffix == ".jsonl":
        return few_shot_from_problems(load_jsonl(path), formatter, question_formatter)
    return _validate_messages(json.loads(path.read_text()))


def _validate_messages(messages: object) -> list[Message]:
    if not isinstance(messages, list) or len(messages) % 2:
        raise ValueError("Few-shot JSON must contain complete user/assistant pairs.")
    result: list[Message] = []
    for index, message in enumerate(messages):
        role: Literal["user", "assistant"] = "assistant" if index % 2 else "user"
        if (not isinstance(message, dict) or message.get("role") != role
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            raise ValueError("Few-shot messages must alternate user and assistant with nonempty text.")
        result.append({"role": role, "content": message["content"]})
    return result
