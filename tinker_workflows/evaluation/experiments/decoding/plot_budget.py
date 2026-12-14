"""Compare total generated tokens and paired GSM8K coverage under three allocations."""
import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt

def summarize(path, attempts):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    groups = {}
    for row in rows:
        groups.setdefault(row["eval_index"], []).append(row)
    assert set(groups) == set(range(32))
    assert all({r.get("sample_index", 0) for r in g} == set(range(attempts)) and len(g) == attempts for g in groups.values())
    return (sum(any(r["correct"] for r in g) for g in groups.values()),
            sum(r["tokens"] for r in rows), sum(r["finish"] == "length" for r in rows))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", action="append", nargs=4, required=True,
                        metavar=("TEMP", "ONE", "TWO", "FOUR"))
    args = parser.parse_args()
    cells = sorted((float(t), [summarize(path, n) for path, n in zip(paths, [1, 2, 4])])
                   for t, *paths in args.cell)
    temps = [t for t, _ in cells]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), layout="constrained")
    fig.suptitle("Qwen3.5-4B · GSM8K · 4,096-token allowance per question", fontweight="bold")
    for i, (label, color, marker) in enumerate([
            ("1 × 4,096", "#166e66", "o"), ("2 × 2,048", "#945a20", "s"),
            ("4 × 1,024", "#60529b", "^")]):
        for metric, ax in enumerate(axes):
            values = [results[i][metric] / (32 if metric else 1) for _, results in cells]
            ax.plot(temps, values, marker=marker, color=color, label=label)
    for ax, title, limit in zip(axes, ["Questions solved out of 32", "Generated tokens per question"], [32, 4096]):
        ax.set(xlabel="Sampling temperature", xticks=temps, ylim=(0, limit), title=title)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, ncol=3, fontsize=8, loc="lower center")
    fig.savefig(Path(__file__).with_name("budget.svg"), metadata={"Date": None})
    print(cells)
