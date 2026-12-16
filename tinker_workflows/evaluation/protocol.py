"""Shared prompt and grading protocol for Qwen math evaluation."""
import json

from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.formatting import first_correct_box as first_correct_box
from tinker_workflows.evaluation.formatting import last_box as last_box

MODEL = "Qwen/Qwen3.5-4B"
SUFFIX = BOXED.prompt_suffix
def default_few_shot(formatter):
    explanation = "Let's spell the word out and number all the letters: 1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. There are 3 r's at positions 3, 8, and 9."
    separator = " " if formatter is BOXED else "\n"
    return [
        {"role": "user", "content": "How many r's are in strawberry?" + formatter.prompt_suffix},
        {"role": "assistant", "content": explanation + separator + formatter.format_answer("3")},
    ]


FEWSHOT = default_few_shot(BOXED)


def load_dataset(path):
    """Read a JSONL evaluation set with unique integer IDs and string answers."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = set()
    for row in rows:
        index = row.get("eval_index")
        if type(index) is not int or index in ids:
            raise ValueError("Every row needs a unique integer eval_index.")
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ("question", "gold_answer")):
            raise ValueError("Every row needs nonempty question and gold_answer strings.")
        ids.add(index)
    if not rows:
        raise ValueError("The dataset is empty.")
    return rows


def grade_completion(decoded, gold_answer):
    """Return the last visible box and whether it matches the gold answer."""
    _, _, visible = decoded.partition("</think>")
    return grade_visible(visible, gold_answer)


def grade_visible(visible, gold_answer):
    return BOXED.grade(visible, gold_answer)


def load_few_shot(choice, directory, formatter=BOXED):
    if choice == "default":
        return default_few_shot(formatter)
    if choice == "off":
        return []
    return validate_few_shot(json.loads((directory / choice).read_text()))


def validate_few_shot(messages):
    if not isinstance(messages, list) or len(messages) % 2:
        raise ValueError("Few-shot JSON must contain complete user/assistant pairs.")
    for index, message in enumerate(messages):
        role = ("user", "assistant")[index % 2]
        if (not isinstance(message, dict) or message.get("role") != role
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            raise ValueError("Few-shot messages must alternate user and assistant with nonempty text.")
    return messages
