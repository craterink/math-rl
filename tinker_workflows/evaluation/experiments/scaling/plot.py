"""Plot the scaling panel from its per-item measurements."""
import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from tinker_workflows.evaluation.models import MODELS


def summarize(rows):
    gsm = [r for r in rows if r["dataset"] == "gsm8k"]
    base = [r for r in gsm if not r["few_shot"]]
    few = [r for r in gsm if r["few_shot"]]
    levels = [[r for r in rows if r["dataset"] == "math500" and r["group"] == level] for level in (1, 4, 5)]
    variants = [r for r in rows if r["dataset"] == "symbolic"]
    pairs = [(a,b) for a,b in combinations(variants,2) if a["group"] == b["group"]]
    acc = lambda rs: mean(r["correct"] for r in rs)
    measured = [r["reasoning_tokens"] for r in base if r["correct"] and r["reasoning_tokens"] is not None]
    return [median(measured) if measured else float("nan"), acc(few)-acc(base),
            *map(acc, levels), mean(a["correct"] != b["correct"] for a,b in pairs), acc(variants), acc(base)]


def plot(path, output):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    colors = {"Qwen":"#2878a7", "thinkingmachines":"#c85a25", "openai":"#398554"}
    for i,(model,(total,active)) in enumerate(MODELS.items(),1):
        subset = [r for r in rows if r["model"] == model]
        if len(subset) != 74:
            raise ValueError(f"Incomplete panel for {model}")
        tokens,gap,easy,hard,hardest,flip,sym_acc,base_acc = summarize(subset)
        originals = {r["id"]:r for r in subset if r["dataset"]=="symbolic"}
        rewrites = [r for r in subset if r["dataset"]=="paraphrase"]
        pure_flip = mean(r["correct"] != originals[r["id"]]["correct"] for r in rewrites)
        color = colors[model.split("/")[0]]
        for ax,x,y in [(axes[0,0],active,tokens),(axes[0,1],total,100*gap),(axes[1,1],total,100*flip)]:
            ax.scatter(x,y,color=color)
            ax.annotate(str(i),(x,y),xytext=(4,4),textcoords="offset points",fontsize=8)
            ax.set_xscale("log")
        axes[1,1].scatter(total,100*pure_flip,marker="x",color=color)
        axes[1,0].plot([1,4,5],[100*easy,100*hard,100*hardest],marker="o",alpha=.65,color=color)
        print(i,model,*(round(v,3) for v in [tokens,gap,easy,hard,hardest,flip,sym_acc,base_acc,pure_flip]))
    for ax,(x,y) in zip(axes.flat,[("Active parameters (B)","Median reasoning tokens on correct GSM8K"),
                                   ("Total parameters (B)","Few-shot gain (percentage points)"),
                                   ("MATH-500 level","Accuracy (%)"),
                                   ("Total parameters (B)","Disagreement (%): instances ●, paraphrases ×")]):
        ax.set(xlabel=x,ylabel=y)
    axes[1,0].set_xticks([1,4,5])
    axes[0,1].axhline(0,color="0.7",lw=.8)
    fig.suptitle("Matched math evaluation across eight Tinker models")
    fig.savefig(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.results,args.output)
