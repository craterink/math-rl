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
    return grade_visible(visible, gold_answer)


def grade_visible(visible, gold_answer):
    answer = last_box(visible)
    correct = bool(answer is not None and verify(
        parse("$" + gold_answer + "$"), parse("$" + answer + "$"),
    ))
    return answer, correct


def first_correct_box(tokens, gold_answer, decode_visible):
    """Return the first token count at which a correct box is visible."""
    text = decode_visible(tokens)
    start = 0
    while (start := text.find(r"\boxed{", start)) >= 0:
        depth = 1
        start += len(r"\boxed{")
        for end in range(start, len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if depth == 0:
                prefix = text[:end + 1]
                if grade_visible(prefix, gold_answer)[1]:
                    low, high = 1, len(tokens)
                    while low < high:
                        mid = (low + high) // 2
                        if decode_visible(tokens[:mid]).startswith(prefix):
                            high = mid
                        else:
                            low = mid + 1
                    return low
                break
    return None


def load_few_shot(choice, directory):
    if choice == "default":
        return FEWSHOT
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
