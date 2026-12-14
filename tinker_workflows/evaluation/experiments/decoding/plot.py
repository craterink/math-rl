"""Plot question-weighted pass@k from the per-question success counts."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from tinker_workflows.evaluation.metrics import pass_at_k

from .plot_temperature import question_counts

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing <temperature>.jsonl rollouts")
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    for temp, color, marker in [
        ("0", "#173b80", "o"), ("0.1", "#3378bd", "v"), ("0.5", "#589ab4", "s"),
        ("0.7", "#b47744", "P"), ("1", "#c74728", "^"),
    ]:
        counts = question_counts(args.directory / f"{temp}.jsonl")
        scores = [pass_at_k(counts, 4, k) for k in range(1, 5)]
        ax.plot(range(1, 5), scores, color=color, marker=marker, linewidth=2,
                markersize=7, linestyle=":" if temp == "0" else "-",
                label="greedy (T=0)" if temp == "0" else temp)
    ax.set_title("Qwen3.5-4B on GSM8K", loc="left", fontweight="bold")
    ax.set(xlabel="Attempts per question (k)", ylabel="Pass@k",
           xticks=[1, 2, 3, 4], xlim=(0.9, 4.1))
    ax.set_ylim(bottom=-0.015)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.legend(title="Temperature", loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.savefig(ROOT / "pass-at-k.svg", metadata={"Date": None})


if __name__ == "__main__":
    main()
