"""Plot how many questions additional draws reach at each temperature."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from tinker_workflows.evaluation.metrics import pass_at_k
from .plot_temperature import question_counts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="One <temperature>.jsonl file per cell")
    args = parser.parse_args()
    temperatures = [i / 10 for i in range(21)]
    counts = []
    for t in temperatures:
        path = args.directory / f"{t:g}.jsonl"
        if t == 0:
            greedy = question_counts(path)
            if any(c not in (0, 4) for c in greedy):
                raise ValueError("Greedy repetitions disagreed")
            counts.append([16 if c else 0 for c in greedy])
        else:
            counts.append(question_counts(path, attempts_per_question=16))
    fig, ax = plt.subplots(figsize=(7.4, 4), layout="constrained")
    for k, color in [(1, "#8996a4"), (4, "#468f88"), (16, "#203c79")]:
        scores = [pass_at_k(group, 16, k) for group in counts]
        ax.plot(temperatures, scores, ".-", color=color, label=f"Pass@{k}")
    ax.set(title="Qwen3.5-4B · GSM8K · 1,024 tokens per attempt",
           xlabel="Sampling temperature", ylabel="Questions solved", ylim=(-.02, 1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(Path(__file__).with_name("parallel-search.svg"), metadata={"Date": None})
