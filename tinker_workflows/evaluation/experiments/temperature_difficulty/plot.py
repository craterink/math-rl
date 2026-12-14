"""Plot MATH-500 outcomes and probability estimates from the sweep directory."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
LEVELS = [1, 3, 5]
COLORS = ["#13766e", "#a04f17", "#5f57ab"]

def load(path):
    return json.loads(path.read_text())

def draw(ax, x, y, level, color):
    ax.plot(x, y, color=color, label=f"Level {level}", linewidth=1.6, marker=".", markersize=4)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)

def main(directory):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained", sharey=True)
    rows = [load(p) for p in directory.glob("math-*.json")]
    temps = [i / 10 for i in range(10, 16)]
    for level, color in zip(LEVELS, COLORS):
        cells = [[r for r in rows if r["level"] == level and r["t"] == t] for t in temps]
        assert all(len(c) == 16 and len({r["eval_index"] for r in c}) == 16 for c in cells)
        assert all({r["eval_index"] for r in c} == {r["eval_index"] for r in cells[0]} for c in cells)
        for ax, metric in zip(axes, [lambda r:r["correct"], lambda r:r["answer"] is None, lambda r:r["finish"] == "length"]):
            draw(ax, temps, [100*np.mean([metric(r) for r in c]) for c in cells], level, color)
    for ax, title in zip(axes, ["Correct final box", "Missing final box", "Reached token cap"]):
        ax.set(title=title, xlabel="Temperature", xticks=temps, ylim=(-3, 103))
    axes[0].set_ylabel("Attempts (%)")
    axes[0].legend(frameon=False)
    fig.suptitle("Qwen3.5-9B · MATH-500 · 4,096-token cap", fontweight="bold")
    fig.savefig(ROOT/"difficulty.svg", metadata={"Date":None})
    fig, axes = plt.subplots(4, 1, figsize=(8, 8), sharex=True, layout="constrained")
    for level, color in zip(LEVELS, COLORS):
        paths = list(directory.glob(f"nucleus-{level}-*.json"))
        assert len(paths) == 16
        runs = [np.array(load(p)) for p in paths]
        series = []
        for start in range(0,4000,100):
            bins = [r[start:start+100] for r in runs if len(r)>=start+100]
            if not bins:
                break
            series.append([start+100, np.median([np.median(b[:,0]) for b in bins]),
                           np.median([np.median(b[:,2]) for b in bins]),
                           100*np.mean([np.mean(b[:,2]>1) for b in bins]),len(bins)])
        x,*ys = np.array(series).T
        for ax,y in zip(axes,ys):
            draw(ax,x,y,level,color)
    for ax,label in zip(axes,["Entropy lower bound (bits)", "Median 20% nucleus size", "Positions needing ≥2 tokens (%)", "Contributing problems"]):
        ax.set_ylabel(label)
    axes[0].legend(ncol=3,frameon=False)
    axes[-1].set_xlabel("Generated-token position (end of 100-token bucket)")
    fig.suptitle("Qwen3.5-9B · MATH-500 · temperature 1",fontweight="bold")
    fig.savefig(ROOT/"probabilities.svg",metadata={"Date":None})

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    main(parser.parse_args().directory)
