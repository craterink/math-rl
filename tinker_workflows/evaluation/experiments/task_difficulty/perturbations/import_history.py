"""Convert original scored JSONL files into portable typed records without sampling."""

import argparse
import json
from pathlib import Path

from tinker_workflows.experiments.results import save_results

from .schema import PerturbationResult


def convert(source: Path, groups: tuple[str, ...]) -> list[PerturbationResult]:
    results = []
    for group in groups:
        with (source / f"{group}.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                for arm, outcome in row["arms"].items():
                    results.append(PerturbationResult(
                        model=row["model"], eval_index=row["i"], draw=row["rep"], arm=arm,
                        correct=outcome["correct"], thinking_tokens=outcome["used"],
                        inserted_tokens=outcome.get("inserted", outcome.get("added", 0)),
                        exposed=outcome.get("exposed", True),
                    ))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", nargs="+", default=["variation", "distraction", "intervention", "roleplay"])
    args = parser.parse_args()
    save_results(args.output, PerturbationResult, convert(args.source, tuple(args.groups)))


if __name__ == "__main__":
    main()
