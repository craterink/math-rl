"""Render the paired comparison from local per-question measurements."""
import json
import math
import random
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

GROUPS = ["L1", "L2", "L3", "L4", "L5", "AIME", "HMMT"]
INK, TEAL, ORANGE, PURPLE = "#192e45", "#007d72", "#c74c22", "#6250ac"


def plot(rows):
    rows = sorted(rows, key=lambda row: row["index"])
    groups = [[r for r in rows if r["group"] == group] for group in GROUPS]
    if len({r["index"] for r in rows}) != 188 or list(map(len, groups)) != [25] * 5 + [30, 33]:
        raise ValueError("Expected all 188 distinct questions")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=.08, right=.97, top=.83, bottom=.11, hspace=.44, wspace=.22)
    fig.text(.08, .95, "Frozen Inkling 2 Mini   /   MATH-500, AIME 2026 and HMMT February 2026",
             fontsize=16, weight="bold", color=INK)
    fig.text(.08, .905, "8,192-token limit   •   25 per MATH level, 30 AIME, 33 HMMT   •   T = 1", color=INK)
    for ax in axes.flat:
        ax.set_xticks(range(7), GROUPS)
        ax.set_xlim(-.5, 6.5)
        ax.axvspan(4.5, 6.5, color="#f3f6fa", zorder=-2)
        ax.grid(axis="y", alpha=.24)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK)

    metrics = [
        ("Tokens to first correct visible box", lambda r: r["first"]),
        ("Total log probability (nats)", lambda r: r["total"]),
        ("Mean surprisal (bits per token)", lambda r: -r["total"] / (r["length"] * math.log(2))),
    ]
    styles = [(TEAL, "o", "Correct"), (ORANGE, "x", "Incorrect or missing"), (PURPLE, "^", "Capped without correct final")]
    for ax, (title, metric) in zip(axes.flat, metrics):
        rng = random.Random(941)
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=10)
        for x, group in enumerate(groups):
            values = []
            for row in group:
                jitter = rng.uniform(-.24, .24)
                value = metric(row)
                if value is None:
                    continue
                values.append(value)
                color, marker, _ = styles[0 if row["correct"] else 2 if row["cap"] else 1]
                ax.scatter(x + jitter, value, color=color, marker=marker, alpha=.62, s=21)
            if values:
                ax.hlines(median(values), x - .3, x + .3, color=INK, lw=2.3)
    axes[0, 0].axhline(4096, ls="--", color="#8796a5", lw=1)

    ax = axes[1, 1]
    ax.set_title("Final answer accuracy", loc="left", weight="bold", color=INK, pad=10)
    for key, color, label, marker in [("initial", "#bb6922", "4,096", "s"), ("correct", TEAL, "8,192", "o"),
                                      ("instant", PURPLE, "Instant", "D")]:
        accuracy = [mean(r[key] for r in group) for group in groups]
        ax.plot(range(5), accuracy[:5], marker=marker, color=color, label=label, lw=2)
        ax.scatter([5, 6], accuracy[5:], marker=marker, color=color)
    ax.set_ylim(-.04, 1.06)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, ncol=3, loc="center left", bbox_to_anchor=(0, .65), fontsize=9)
    handles = [Line2D([], [], color=c, marker=m, ls="", label=s) for c, m, s in styles]
    handles.append(Line2D([], [], color=INK, label="Median"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.065, .015), ncol=4, frameon=False)
    fig.savefig(Path(__file__).with_name("difficulty.png"), dpi=155)


if __name__ == "__main__":
    plot([json.loads(line) for line in Path("inkling-difficulty.jsonl").read_text().splitlines()])
