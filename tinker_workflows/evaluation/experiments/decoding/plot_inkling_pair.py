"""Compare individual attempts on a fixed set of level-5 questions."""
import argparse
import json
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

def script_drift(text):
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 100 and sum("LATIN" not in unicodedata.name(c, "") for c in letters) / len(letters) >= .2

def main(directory):
    rows = [json.loads(path.read_text()) for path in directory.glob("*.json")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True, layout="constrained")
    panels = {}
    paired_ids = None
    for model, label, color in [("Inkling-2-Mini-Base", "Mini Base", "#625694"),
                                ("Inkling-2-Mini", "Mini (post-trained)", "#08796c")]:
        selected = [r for r in rows if r["model"].endswith("/"+model)]
        series = []
        matrices = []
        for t in [0.7, 1.0, 1.25, 1.5, 1.75, 2.0]:
            cell = sorted((r for r in selected if r["temperature"] == t), key=lambda r: (r["problem"],r["seed"]))
            keys = [(r["problem"], r["seed"]) for r in cell]
            if paired_ids is None:
                paired_ids = keys
            assert keys == paired_ids and len(keys) == len(set(keys)) == 48
            assert len({q for q,_ in keys}) == 24 and {s for _,s in keys} == {0,1}
            outcomes = np.array([r["correct"] for r in cell]).reshape(24,2)
            matrices.append(outcomes.mean(axis=1))
            series.append((t, outcomes.mean(), np.mean([r["answer"] is not None for r in cell]), np.mean([script_drift(r["text"]) for r in cell])))
            print(label, t, int(outcomes.sum()), sum(r["answer"] is not None for r in cell),
                  sum(r["finish"] == "length" for r in cell), sum(script_drift(r["text"]) for r in cell))
        panels[label] = np.array(matrices)
        x, accuracy, boxed, drift = zip(*series)
        for ax, y in zip(axes, [accuracy, boxed, drift]):
            ax.plot(x, y, "o-", label=label, color=color)
    for ax, title in zip(axes, ["Correct final box", "Complete box present", "Script drift in output"]):
        ax.set(title=title, xlabel="Sampling temperature", ylim=(-.04,1.04))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Inkling 2 Mini · MATH-500 level 5 · 2,048 tokens per attempt")
    fig.savefig(Path(__file__).with_name("inkling-pair.svg"),metadata={"Date":None})
    delta = panels["Mini (post-trained)"] - panels["Mini Base"]
    rng = np.random.default_rng(952)
    for index in [3,4,5]:
        difference = delta[index] - delta[0]
        samples = rng.choice(difference, (10000,24), replace=True).mean(axis=1)
        print("Change in post-training advantage vs T=0.7", index, difference.mean(), np.quantile(samples,[.025,.975]))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
