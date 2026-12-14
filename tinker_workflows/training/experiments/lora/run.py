"""Run matched Inkling LoRA pilots, sharing the all-target rank-16 baseline."""
import argparse
import asyncio
from pathlib import Path

from tinker_workflows.training import train

ARMS = {f"rank-{rank}": (rank, train.TARGETS) for rank in (4, 16, 64)}
ARMS.update({target: (16, [target]) for target in train.TARGETS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for name in args.arms:
        rank, targets = ARMS[name]
        options = train.parse_args([
            "--run-dir", str(args.directory / name), "--no-save",
            "--steps", str(args.steps), "--seed", str(args.seed),
            "--rank", str(rank), "--targets", *targets,
            "--groups-per-step", "8", "--group-size", "8",
            "--eval-examples", "64", "--eval-every", "5",
            "--eval-budgets", "2048", "4096",
            "--screen-cache", str(args.directory / "screen"),
        ])
        print(f"Starting {name}", flush=True)
        asyncio.run(train.run(options))


if __name__ == "__main__":
    main()
