"""Compare total generated tokens and paired GSM8K coverage under three allocations."""
import json
import sys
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
    results = [summarize(path, n) for path, n in zip(sys.argv[1:], [1, 2, 4])]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained")
    fig.suptitle("Qwen3.5-4B · GSM8K at temperature 0.5", fontweight="bold")
    for ax, values, title in zip(axes, zip(*results), ["Questions solved out of 32", "Generated tokens per question"]):
        if ax is axes[1]:
            values = [round(v / 32) for v in values]
        bars = ax.barh(["1 × 4,096", "2 × 2,048", "4 × 1,024"], values, color="#167c77")
        ax.bar_label(bars, padding=3)
        ax.set_xlim(0, 32 if ax is axes[0] else 4500)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(Path(__file__).with_name("budget.svg"), metadata={"Date": None})
    print(results)
