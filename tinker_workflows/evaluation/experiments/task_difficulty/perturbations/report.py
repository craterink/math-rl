"""Summarize saved paired robustness and follow-up results."""

import argparse
from collections import defaultdict
from pathlib import Path

from tinker_workflows.experiments.results import load_results

from .analysis import CATEGORIES, paired_rows, retention
from .schema import PerturbationResult


def report(directory: Path) -> None:
    rows = load_results(directory / "robustness.jsonl", PerturbationResult)
    by_model = defaultdict(list)
    for row in rows:
        by_model[row.model].append(row)
    for model, records in [*sorted(by_model.items()), ("pooled", rows)]:
        print(model)
        for category in CATEGORIES:
            kept, total = retention(records, category)
            print(f"  {category}: {kept}/{total} ({kept / total:.1%})" if total else f"  {category}: undefined")
    for name in ("budget", "distance"):
        records = load_results(directory / f"{name}.jsonl", PerturbationResult)
        arms = defaultdict(list)
        for row in records:
            arms[row.arm].append(row.correct)
        print(name)
        for arm, correctness in sorted(arms.items()):
            print(f"  {arm}: {sum(correctness)}/{len(correctness)}")
        if name == "distance":
            matched = [row for row in paired_rows(records).values() if {"boundary", "boundary_control"} <= row.keys()]
            print("  matched boundary pairs:", len(matched))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
