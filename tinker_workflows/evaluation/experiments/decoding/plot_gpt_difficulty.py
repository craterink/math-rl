"""Plot pass@1 and pass@4 from matched GPT-OSS temperature sweeps."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def rates(directory):
    points = []
    questions = None
    for path in sorted(directory.glob("*.jsonl"), key=lambda p: float(p.stem)):
        groups = defaultdict(dict)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            attempts = groups[row["eval_index"]]
            seed = row["sample_index"]
            if seed in attempts or type(row["correct"]) is not bool:
                raise ValueError(f"Invalid sample in {path}")
            attempts[seed] = row["correct"]
        if len(groups) != 32 or any(set(g) != set(range(4)) for g in groups.values()):
            raise ValueError(f"Incomplete temperature cell in {path}")
        if questions is not None and set(groups) != questions:
            raise ValueError("Question set changed across temperatures")
        questions = set(groups)
        points.append((float(path.stem), sum(sum(g.values()) for g in groups.values())/128,
                       sum(any(g.values()) for g in groups.values())/32))
    return points

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gsm8k", type=Path)
    parser.add_argument("math", type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 3.3), layout="constrained")
    for ax, name, directory in zip(axes, ["GSM8K", "MATH-500 level 3"], [args.gsm8k, args.math]):
        x, one, four = zip(*rates(directory))
        ax.plot(x, four, "o-", color="#ac4919", label="Pass@4")
        ax.plot(x, one, "s--", color="#304e84", label="Pass@1")
        ax.set(title=name, xlabel="Sampling temperature", ylim=(-.04, 1.06), xticks=[0,.5,1,1.5,2])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle("GPT-OSS-20B · 32 questions per benchmark · 1,024 tokens per attempt")
    fig.savefig(Path(__file__).with_name("gpt-difficulty.svg"), metadata={"Date":None})
