"""Plot per-question tokens to a correct completion across a panel of models."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import matplotlib.pyplot as plt


def plot(path, output):
    costs = defaultdict(dict)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["dataset"]=="gsm8k" and not row["few_shot"]:
            costs[int(row["id"])][row["model"]] = row["tokens"] if row["correct"] else float("inf")
    panel = set(next(iter(costs.values())))
    if len(panel)!=8 or any(set(group)!=panel for group in costs.values()):
        raise ValueError("Missing model attempts")
    ordered = sorted((median(group.values()),q) for q,group in costs.items())
    fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
    for i,(v,q) in enumerate(ordered):
        capped=v==float("inf")
        ax.scatter(i,4096 if capped else v,marker="^" if capped else "o",color="#24678a")
        print(q, "unresolved" if capped else v, sum(x< float("inf") for x in costs[q].values()))
    ax.axhline(4096,color=".7",ls="--")
    ax.set_xticks(range(len(ordered)),[str(q) for _,q in ordered],rotation=40)
    ax.set(xlabel="GSM8K test question index",ylabel="Median generated tokens",title="Token cost for the median of eight model attempts")
    fig.savefig(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    plot(args.panel,args.output)
