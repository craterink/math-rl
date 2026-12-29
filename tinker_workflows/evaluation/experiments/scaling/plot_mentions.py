"""Plot cumulative first mentions over absolute tokens and fraction of reasoning."""
import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

from tinker_workflows.evaluation.models import MODELS


def plot(path, output):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
    for model in MODELS:
        group = [r for r in rows if r["model"] == model]
        if len(group) != 12 or len({r["id"] for r in group}) != 12:
            raise ValueError(f"Missing or duplicate {model} records")
        hits = [r for r in group if r["first_token"] is not None]
        absolute = sorted(r["first_token"] for r in hits)
        relative = sorted(r["first_token"]/r["reasoning_tokens"] for r in hits)
        for ax, values, end in zip(axes, [absolute,relative], [4096,1]):
            counts = [i/len(group) for i in range(len(values)+1)]
            ax.step([0,*values,end],[*counts,counts[-1]],where="post",label=model.split("/")[-1])
        print(model, len(hits), median(absolute) if hits else None, median(relative) if hits else None,
              sum(r["mentioned"] and not r["correct"] for r in group),
              sum(r["mentioned"] and r["first_token"] is None for r in group))
    axes[0].set(xscale="symlog", xlim=(0,4096), xlabel="Reasoning tokens emitted", ylabel="Fraction of all 12 questions")
    axes[1].set(xlim=(0,1),xlabel="Fraction of the full reasoning trace")
    axes[1].legend(fontsize=8)
    fig.suptitle("When does the gold numeral first appear?")
    fig.savefig(output)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    plot(args.results,args.output)
