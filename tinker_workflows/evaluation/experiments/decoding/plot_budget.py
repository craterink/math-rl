"""Compare GSM8K questions solved under three allocations."""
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
    return sum(any(r["correct"] for r in g) for g in groups.values())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", action="append", nargs=4, required=True,
                        metavar=("TEMP", "ONE", "TWO", "FOUR"))
    args = parser.parse_args()
    cells = sorted((float(t), [summarize(path, n) for path, n in zip(paths, [1, 2, 4])])
                   for t, *paths in args.cell)
    temps = [t for t, _ in cells]
    fig, ax = plt.subplots(figsize=(6.6, 3.8), layout="constrained")
    fig.suptitle("Qwen3.5-4B · GSM8K · 4,096-token allowance per question", fontweight="bold")
    for i, (label, color, marker) in enumerate([
            ("1 × 4,096", "#166e66", "o"), ("2 × 2,048", "#945a20", "s"),
            ("4 × 1,024", "#60529b", "^")]):
        ax.plot(temps, [results[i] for _, results in cells], marker=marker, color=color, label=label)
    ax.set(xlabel="Sampling temperature", ylabel="Questions solved out of 32", xticks=temps, ylim=(0, 32))
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower center")
    fig.savefig(Path(__file__).with_name("budget.svg"), metadata={"Date": None})
    print(cells)
