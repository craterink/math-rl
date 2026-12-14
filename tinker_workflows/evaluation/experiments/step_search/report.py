"""Report question coverage and total model tokens for complete paired pilot runs."""
import argparse
import json
from pathlib import Path


def summarize(directory):
    arms = {}
    for path in directory.glob("*.json"):
        row = json.loads(path.read_text())
        by_question = arms.setdefault(row["strategy"], {})
        if row["question"] in by_question or len(row["correct"]) != 4:
            raise ValueError(f"Unexpected result in {path}")
        by_question[row["question"]] = row
    if set(arms) != {"judge","random","independent"} or any(
        set(arm) != set(arms["independent"]) for arm in arms.values()
    ):
        raise ValueError("Expected the same questions from all three arms")
    solved = {}
    for name, arm in arms.items():
        solved[name] = {q for q,r in arm.items() if any(r["correct"])}
        tokens = {key:sum(r[key] for r in arm.values())
                  for key in ["generator_input","generator_output","judge_input","judge_output"]}
        print(f"{name}: {len(solved[name])}/{len(arm)} solved, "
              f"{sum(sum(r['correct']) for r in arm.values())}/{len(arm)*4} correct final branches; {tokens}")
    for other in ("independent", "random"):
        print(f"Judge vs {other}: {sorted(solved['judge'] - solved[other])} gained, "
              f"{sorted(solved[other] - solved['judge'])} lost")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
