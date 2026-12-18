"""Graduate science questions and the controlled biology transfer panel."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import random

from .download import read_verified
from .problem import Problem, permute_choices


def load_gpqa_diamond(split: str = "test", *, seed: int = 41) -> list[Problem]:
    if split != "test":
        raise ValueError("GPQA Diamond only provides a test set")
    data = read_verified(
        "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv",
        "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305",
    )
    rng = random.Random(seed)
    rows = []
    for i, row in enumerate(csv.DictReader(io.StringIO(data))):
        choices = [row["Correct Answer"], *(row[f"Incorrect Answer {j}"] for j in range(1, 4))]
        order = rng.sample(range(4), 4)
        problem = Problem(
            eval_index=i, source_id=f"gpqa_diamond/{i}", question=row["Question"],
            choices=choices, choice_labels="ABCD", choice_style="parentheses", gold_answer="A",
        )
        rows.append(permute_choices(problem, order))
    return rows


def load_biology(split: str = "test") -> list[Problem]:
    """Vary the incidental label while keeping biology content and options fixed."""
    if split != "test":
        raise ValueError("The biology panel only provides a test set")
    items = json.loads(Path(__file__).with_name("biology.json").read_text())
    rows = []
    for item in items:
        for label, cohort in (("67", "both"), ("68", "6"), ("87", "7"), ("88", "neither")):
            rows.append(Problem(
                eval_index=len(rows), source_id=f"{item['pair']}-{label}", subject="biology",
                pair=item["pair"], cohort=cohort, question=item["question"].format(label=label),
                choices=item["choices"].copy(), choice_labels="1234", choice_style="compact",
                gold_answer=item["gold_answer"],
            ))
    return rows
