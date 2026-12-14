"""Plot pass@4 against temperature from local runner outputs."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent


def question_counts(path, attempts_per_question=4):
    groups = defaultdict(dict)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        attempts = groups[row["eval_index"]]
        index = row["sample_index"]
        if index in attempts or type(row["correct"]) is not bool:
            raise ValueError(f"Invalid sample in {path}")
        attempts[index] = row["correct"]
    if set(groups) != set(range(32)) or any(set(a) != set(range(attempts_per_question)) for a in groups.values()):
        raise ValueError(f"Expected {attempts_per_question} attempts for each of the first 32 test items in {path}")
    return [sum(attempts.values()) for attempts in groups.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", action="append", nargs=2, metavar=("LABEL", "DIRECTORY"), required=True,
                        help="Directory containing one <temperature>.jsonl per measured temperature")
    parser.add_argument("--output", type=Path, default=ROOT / "temperature.svg")
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    markers = ["o", "s", "^", "D"]
    qwen_colors = ["#23447b", "#3975a6", "#528da0"]
    for index, (label, directory) in enumerate(args.series):
        files = sorted(Path(directory).glob("*.jsonl"), key=lambda p: float(p.stem))
        if not files:
            raise ValueError(f"No measurements in {directory}")
        rates = [sum(c > 0 for c in question_counts(p)) / 32 for p in files]
        ax.plot([float(p.stem) for p in files], rates, marker=markers[index % len(markers)],
                markersize=5, color=qwen_colors[index % 3] if label.startswith("Qwen") else "#b44a16",
                linestyle="-" if label.startswith("Qwen") else "--", linewidth=1.7, label=label)
    ax.set_title("GSM8K pass@4 by temperature\n" + " · ".join(label for label, _ in args.series),
                 loc="left", fontweight="bold", fontsize=13)
    ax.set(xlabel="Sampling temperature", ylabel="GSM8K pass@4",
           xticks=[i / 5 for i in range(11)], xlim=(-.04, 2.04), ylim=(-.025, 1.025))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(args.output, metadata={"Date": None})


if __name__ == "__main__":
    main()
