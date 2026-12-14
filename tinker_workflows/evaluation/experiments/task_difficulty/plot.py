"""Plot two-model capped token costs and fit MATH levels from labeled questions."""
import argparse
import csv
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from statistics import mean


def read_costs(path, cap):
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups[(row["dataset"], row["source_index"], row["level"])].append(row)
    costs = {}
    for key, group in groups.items():
        if sorted(row["sample_index"] for row in group) != [0, 1, 2]:
            raise ValueError(f"Expected three attempts per question: {key}")
        order_costs = []
        for order in permutations(group):
            spent = 0
            for row in order:
                if not 0 < row["tokens"] <= cap:
                    raise ValueError("Sample length inconsistent with cap")
                spent += row["tokens"]
                if row["correct"]:
                    break
            else:
                spent = len(group) * cap
            order_costs.append(spent)
        costs[key] = np.mean(order_costs)
    return costs


def fit_predict(x_train, y_train, x_test):
    design = lambda x: np.column_stack((np.ones(len(x)), np.log2(x)))
    coef = np.linalg.lstsq(design(x_train), y_train, rcond=None)[0]
    return np.clip(design(x_test) @ coef, 1, 5)


def plot(args):
    small, large = (read_costs(path, args.cap) for path in (args.small, args.large))
    if small.keys() != large.keys():
        raise ValueError("Models must answer the same questions")
    keys = sorted(small)
    x = np.array([[small[key], large[key]] for key in keys])
    math = np.array([key[0] == "math500" for key in keys])
    y = np.array([key[2] for key in keys if key[0] == "math500"])
    labeled = x[math]
    folds = np.zeros(len(y), dtype=int)
    rng = np.random.default_rng(2026)
    for level in range(1, 6):
        indices = rng.permutation(np.flatnonzero(y == level))
        folds[indices] = np.arange(len(indices)) % 4
    predicted = np.zeros(len(y))
    for fold in range(4):
        held = folds == fold
        predicted[held] = fit_predict(labeled[~held], y[~held], labeled[held])
    gsm_scores = fit_predict(labeled, y, x[~math])
    def ranks(values):
        return [mean(np.flatnonzero(np.sort(values) == v)) for v in values]

    with args.output.with_suffix(".csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "source_index", "math_level", "tokens_4b", "tokens_9b", "estimated_level"])
        for key, costs, score in zip(keys, x, fit_predict(labeled, y, x)):
            writer.writerow([*key, *np.round(costs, 1), round(score, 3)])

    print("Cross-validated MAE, constant-3 MAE, Spearman correlation:",
          np.mean(abs(y-predicted)), np.mean(abs(y-3)), np.corrcoef(ranks(y), ranks(predicted))[0, 1])
    print("GSM8K fitted level quartiles:", np.percentile(gsm_scores, [25, 50, 75]))
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    bounds = [x.min() * 0.85, args.cap * 3 * 1.15]
    grid = np.geomspace(*bounds, 120)
    xx, yy = np.meshgrid(grid, grid)
    zz = fit_predict(labeled, y, np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    contours = ax.contour(xx, yy, zz, levels=[1.5, 2, 2.5, 3, 3.5, 4, 4.5], colors="0.6", linewidths=0.8)
    ax.clabel(contours, fmt="%.1f")
    for level, color in enumerate(plt.cm.viridis(np.linspace(0.1, 0.9, 5)), 1):
        pts = labeled[y == level]
        ax.scatter(*pts.T, label=f"MATH level {level}", color=color, edgecolor="black", linewidth=0.5, alpha=0.8)
    ax.scatter(*x[~math].T, marker="x", color="#c13c45", label="GSM8K")
    ax.set(xscale="log", yscale="log", xlim=bounds, ylim=bounds,
           xlabel="Qwen3.5-4B capped tokens to a correct completion",
           ylabel="Qwen3.5-9B capped tokens to a correct completion",
           title="Math difficulty under a three-attempt budget")
    ax.legend(fontsize=8)
    fig.savefig(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--large", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    plot(parser.parse_args())
