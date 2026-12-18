"""Multiple-choice BIG-Bench Hard tasks."""

import json

from .download import read_verified
from .problem import Problem


def _load_bbh(task: str, split: str, digest: str) -> list[Problem]:
    if split != "test":
        raise ValueError(f"{task} only provides a test set")
    url = f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/{task}.json"
    examples = json.loads(read_verified(url, digest))["examples"]
    return [
        Problem(eval_index=i, source_id=f"bbh/{task}/{i}", subject=task,
                question=row["input"], gold_answer=row["target"].strip("() "))
        for i, row in enumerate(examples)
    ]


def load_date_understanding(split: str = "test") -> list[Problem]:
    return _load_bbh("date_understanding", split, "0148d4ac5fca05b2f82373e5fef7208e15363b9c6079493034d77b3dab496bf5")


def load_logical_deduction_seven_objects(split: str = "test") -> list[Problem]:
    return _load_bbh(
        "logical_deduction_seven_objects", split,
        "2896c7e3482eea318dd37bcc370d24ec3cc91e8374c1784287b5dbd38a529e33",
    )
