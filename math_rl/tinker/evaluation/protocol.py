"""Shared prompt and grading protocol for Qwen math evaluation."""
import json

from math_verify import parse, verify

MODEL = "Qwen/Qwen3.5-4B"
SUFFIX = r" Write your answer in \boxed{} format."
FEWSHOT = [
    {"role": "user", "content": "How many r's are in strawberry?" + SUFFIX},
    {"role": "assistant", "content": r"Let's spell the word out and number all the letters: 1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. We have r's at positions 3, 8, and 9. \boxed{3}"},
]


def last_box(text):
    start = text.rfind(r"\boxed{")
    if start == -1:
        return None
    start += len(r"\boxed{")
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return None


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
    answer = last_box(visible)
    correct = bool(answer is not None and verify(
        parse("$" + gold_answer + "$"), parse("$" + answer + "$"),
    ))
    return answer, correct
