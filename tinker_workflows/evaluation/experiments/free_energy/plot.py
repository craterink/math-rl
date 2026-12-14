"""Plot within-budget solve rates and success-conditioned relative entropy."""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

TEMPERATURES = [.5, 1., 1.25, 1.5, 1.75, 2.]

def main(directory):
    cal = [json.loads(p.read_text()) for p in directory.glob("cal-*.json")]
    rows = [json.loads(p.read_text()) for p in directory.glob("eval-*.json")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    rng = np.random.default_rng(402)
    cells = {}
    for level, color in [(1,"#08796c"),(3,"#ba6926"),(5,"#65549b")]:
        selected = [r for r in rows if r["level"] == level]
        items = sorted({r["item"] for r in selected})
        assert items
        lengths = []
        for i in items:
            good = [r["tokens"] for r in cal if r["item"]==i and r["correct"] and r["finish"]=="stop"]
            lengths.append(np.mean(good))
            assert all(r["cap"]==math.ceil(10*np.mean(good)) for r in selected if r["item"]==i)
        print("Level, items, mean of item means:",level,items,np.mean(lengths))
        rates, medians, lows, highs = [], [], [], []
        for t in TEMPERATURES:
            cell = [r for r in selected if r["temperature"]==t]
            keys = [(r["item"],r["seed"]) for r in cell]
            assert len(keys)==len(set(keys))==4*len(items) and set(keys)=={(i,s) for i in items for s in range(100,104)}
            counts = np.array([sum(r["correct"] for r in cell if r["item"]==i) for i in items])
            p = counts.mean()/4
            rates.append(p)
            posterior = rng.beta(counts+.5,4-counts+.5,size=(50000,len(items))).mean(axis=1)
            draws = -np.log(posterior)
            lo, med, hi = np.quantile(draws,[.025,.5,.975])
            cells[level,t] = draws
            medians.append(med)
            lows.append(lo)
            highs.append(hi)
            print(t,counts, "solved",counts.sum(),"missing box",sum(r["answer"] is None for r in cell),
                  "cap",sum(r["finish"]=="length" for r in cell),"KL plug-in", -math.log(p) if p else "unresolved",
                  "posterior KL", np.round([lo,med,hi],3))
        axes[0].plot(TEMPERATURES, rates, "o-",color=color,label=f"Level {level}")
        axes[1].fill_between(TEMPERATURES,lows,highs,color=color,alpha=.1)
        axes[1].plot(TEMPERATURES,medians,"o-",color=color)
    for t in TEMPERATURES:
        print(t, "KL differences vs L1 (L3,L5), posterior intervals + median",
              [np.round(np.quantile(cells[l,t]-cells[1,t],[.025,.5,.975]),3) for l in [3,5]])
    for ax in axes:
        ax.set_xlabel("Sampling temperature")
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set(ylabel="Fraction with correct final box",ylim=(-.03,1.03))
    axes[0].axhline(.5,color="#555555",linestyle=":",linewidth=1)
    axes[0].legend(frameon=False)
    axes[1].set_ylabel("Success-conditioned KL (nats)")
    fig.suptitle("GPT-OSS-120B · length-matched MATH-500")
    fig.savefig(Path(__file__).with_name("length-matched.svg"), metadata={"Date":None})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    main(parser.parse_args().directory)
