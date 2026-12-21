"""Plot the same questions at each model's published HMMT score."""
import json
import math
import random
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK = "#192e45"
STYLES = [("#007d72", "o", "Correct"), ("#c74c22", "x", "Incorrect or missing"),
          ("#6250ac", "^", "Capped without correct answer")]


def plot(rows):
    models = sorted({(r["score"], r["model"]) for r in rows})
    indices = sorted({r["index"] for r in rows})
    by_key = {(r["model"], r["index"], r["thinking"]): r for r in rows}
    if len(models) != 4 or len(indices) != 25 or len(rows) != 200 or len(by_key) != 200:
        raise ValueError("Expected 25 paired questions on all four models")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.subplots_adjust(left=.05, right=.98, top=.81, bottom=.16, wspace=.22, hspace=.58)
    fig.text(.05, .94, "Qwen   /   How does math ability relate to the way a model answers?",
             size=19, color=INK, weight="bold")
    fig.text(.05, .895, "25 MATH-500 level-3 questions   •   X-axis shows published HMMT February 2025 scores   •   One draw per question, T = 1", color=INK)
    labels = [f"{score:g}%\n" + name.removeprefix("Qwen").replace("-A", "\nA") for score, name in models]
    rng = random.Random(41)
    jitter = {i: rng.uniform(-1.08, 1.08) for i in indices}
    for thinking, axes_row in zip([True, False], axes):
        mode = "Thinking" if thinking else "Instant"
        for ax, title, metric in zip(axes_row, ["Tokens to first correct box", "Total log probability (nats)",
                                                "Mean surprisal (bits/token)"], ["first", "total", "bits"]):
            ax.set_title(f"{mode}  /  {title}", loc="left", color=INK, size=12, weight="bold", pad=12)
            ax.set_xticks([s for s, _ in models], labels, fontsize=9)
            ax.set_xlim(71.5, 97.5)
            ax.grid(axis="y", alpha=.25)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=6, colors=INK)
            ax.spines[["top", "right", "left"]].set_visible(False)
            for x, name in models:
                values = []
                for i in indices:
                    r = by_key[name, i, thinking]
                    y = -r["total"] / (r["length"] * math.log(2)) if metric == "bits" else r[metric]
                    if y is None:
                        continue
                    values.append(y)
                    color, marker, _ = STYLES[0 if r["correct"] else 2 if r["cap"] else 1]
                    ax.scatter(x + jitter[i], y, s=24, color=color, marker=marker, alpha=.65)
                if values:
                    ax.hlines(median(values), x - 1.3, x + 1.3, color=INK, lw=2.4)
    handles = [Line2D([], [], color=c, marker=m, ls="", label=s) for c, m, s in STYLES]
    handles.append(Line2D([], [], color=INK, label="Median"))
    fig.legend(handles=handles, ncol=4, loc="lower left", bbox_to_anchor=(.04, .045), frameon=False)
    fig.text(.05, .025, "Thinking includes up to 8,192 tokens. Instant counts generated tokens through the first box. Horizontal jitter separates questions.", color=INK)
    fig.savefig(Path(__file__).with_name("traces.png"), dpi=155)


if __name__ == "__main__":
    plot([json.loads(line) for line in Path("qwen-difficulty.jsonl").read_text().splitlines()])
