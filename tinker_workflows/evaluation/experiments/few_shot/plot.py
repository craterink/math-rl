"""Plot pass@1 and pass@4 from completed runs of the few-shot pilot."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def load_cells(directory):
    cells = defaultdict(dict)
    for path in sorted(directory.glob("*.json")):
        row = json.loads(path.read_text())
        key = (row["level"], row["temp"], row["shots"])
        attempt = (row["question"], row["seed"])
        if attempt in cells[key] or type(row["correct"]) is not bool:
            raise ValueError(f"Invalid record in {path}")
        cells[key][attempt] = row
    return cells


def plot(directory):
    cells = load_cells(directory)
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(7.5, 5.5),
                             layout="constrained")
    shots = [0, 1, 2, 4]
    for col, level in enumerate([1, 5]):
        ids = {i for i, _ in cells[level, .7, 0]}
        if len(ids) != 8:
            raise ValueError("Expected eight distinct questions per level")
        attempts = {(i, s) for i in ids for s in range(4)}
        axes[0, col].set_title(f"MATH level {level}")
        for temp, color, marker in [(.7, "#386ca2", "o"), (1.35, "#ac5027", "s")]:
            success, coverage = [], []
            for n in shots:
                cell = cells[level, temp, n]
                if set(cell) != attempts:
                    raise ValueError(f"Missing or extra attempts for {(level, temp, n)}")
                records = list(cell.values())
                correct = [r for r in records if r["correct"]]
                success.append(len(correct) / 32)
                coverage.append(len({r["question"] for r in correct}) / 8)
                caps = sum(r["finish"] == "length" for r in records)
                boxes = sum(r["answer"] is not None for r in records)
                print(level, temp, n, len(correct), int(coverage[-1]*8), caps, boxes)
            for ax, values in zip(axes[:, col], [success, coverage]):
                ax.plot(shots, values, marker=marker, color=color, label=f"T = {temp}")
                ax.set(ylim=(-.04, 1.04), xticks=shots)
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.grid(axis="y", alpha=.2)
                ax.spines[["right", "top"]].set_visible(False)
        axes[1, col].set_xlabel("Worked examples")
    axes[0, 0].set_ylabel("Pass@1")
    axes[1, 0].set_ylabel("Pass@4")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Qwen3.5-9B · MATH-500 · 4,096 tokens per attempt", fontweight="bold")
    fig.savefig(Path(__file__).with_name("few-shot.svg"), metadata={"Date": None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
