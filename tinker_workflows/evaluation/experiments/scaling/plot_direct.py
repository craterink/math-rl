"""Compare immediate correctness with total correctness under the same prompt."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from tinker_workflows.evaluation.models import MODELS


def plot(path, output):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, layout="constrained")
    models = sorted(MODELS, key=lambda model: MODELS[model][0])
    labels = [f"{model.split('/')[-1]} ({MODELS[model][0]}B)" for model in models]
    ids = {row["id"] for row in rows}
    if len(ids) != 12:
        raise ValueError("Expected the 12 shared GSM8K items")
    for ax, default in zip(axes, (True, False)):
        for i, model in enumerate(models):
            group = [r for r in rows if r["model"] == model and (r["effort"] is None) == default]
            if len(group) != len(ids) or {r["id"] for r in group} != ids:
                raise ValueError(f"Incomplete {model} group")
            correct = sum(r["correct"] for r in group)
            immediate = sum(r["correct"] and r["direct"] for r in group)
            print(model, group[0]["effort"], correct, immediate,
                  sum(r["reasoning_tokens"] == 0 for r in group))
            ax.barh(i, correct, color="#c8d6df", label="Any correct" if i == 0 else None)
            ax.barh(i, immediate, color="#206487", label="Immediate and correct" if i == 0 else None)
        ax.set(xlim=(0, 12), xticks=range(0, 13, 2), xlabel="Questions solved out of 12",
               title="Default effort" if default else "Lowest effort (GPT-OSS: low)")
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Direct answers with an identical zero-shot prompt")
    fig.savefig(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(args.results, args.output)
