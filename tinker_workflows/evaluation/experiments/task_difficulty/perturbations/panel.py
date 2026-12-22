"""Frozen question families from the paired level-three robustness study."""

import json
from dataclasses import replace
from pathlib import Path

from tinker_workflows.data.problem import FreeResponseProblem

ROOT = Path(__file__).resolve().parent


def load_panel() -> dict[int, FreeResponseProblem]:
    rows = json.loads((ROOT / "panel.json").read_text())
    return {
        row["i"]: FreeResponseProblem(
            eval_index=row["i"], question=row["question"], gold_answer=str(row["gold"]),
            level=row["level"], subject=row["subject"],
        )
        for row in rows
    }


def load_question_edits(group: str) -> dict[tuple[int, str], FreeResponseProblem]:
    panel = load_panel()
    rows = json.loads((ROOT / f"{group}.json").read_text())
    return {
        (row["i"], row["arm"]): replace(
            panel[row["i"]], question=row["question"], gold_answer=str(row["gold"]),
        )
        for row in rows
    }
