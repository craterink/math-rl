"""Plot rolling sampled-token surprisal from local Tinker completions responses."""
import argparse
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

WINDOW = 24
CASES = [(1, 0, "Robe fabric"), (3, 1, "Weekly sprints")]
TEMPERATURES = [0.75, 1.0, 1.25]


def plot(directory):
    fig = plt.figure(figsize=(10, 6.2), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=[6, .4, 2])
    ax = fig.add_subplot(grid[0])
    notes = fig.add_subplot(grid[2])
    notes.axis("off")
    labels, excerpts = [], []
    norm = PowerNorm(gamma=.5, vmin=0, vmax=6.5)
    for index, (question, seed, title) in enumerate(CASES):
        for arm, temperature in enumerate(TEMPERATURES):
            data = json.loads((directory / f"{question}-{seed}-{temperature}.json").read_text())
            tokens = data["logprobs"]["tokens"]
            bits = -np.asarray(data["logprobs"]["token_logprobs"]) / np.log(2)
            rolling = np.convolve(bits, np.ones(WINDOW) / WINDOW, mode="valid")
            y = 3 * index + arm
            # Each window is positioned at the midpoint of its generated token indices.
            left = WINDOW / 2
            image = ax.imshow(rolling[None, :], cmap="magma_r", norm=norm, aspect="auto",
                              interpolation="nearest", extent=[left, left+len(rolling), y-.33, y+.33])
            boundary = tokens.index("</think>") + 1
            ax.plot([boundary, boundary], [y-.39, y+.39], color="#008676", lw=2)
            labels.append(f"{title}   T={temperature:g}")
            if temperature == 1.25 and index == 1:
                for tag, start in [("A", int(rolling.argmin())), ("B", int(rolling.argmax()))]:
                    ax.annotate(tag, (start + WINDOW/2, y-.34), ha="center", va="bottom",
                                fontsize=9, fontweight="bold")
                    excerpt = " ".join("".join(tokens[start:start+WINDOW]).split())
                    excerpts.append((tag, rolling[start], excerpt))
    ax.set(xlim=(0, 1024), ylim=(5.7, -.8), yticks=range(6), yticklabels=labels,
           xlabel="Generated token position")
    ax.set_title("Qwen3.5-4B  |  Surprisal along six correct GSM8K solutions",
                 loc="left", weight="bold", pad=16)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.axvline(-5, color="#008676", label="End of reasoning")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    cb = fig.colorbar(image, cax=fig.add_subplot(grid[1]), orientation="horizontal",
                      ticks=[0, .25, 1, 2, 4, 6])
    cb.set_label("24-token moving mean surprisal (bits per token) · darker = less expected")
    for y, (tag, score, excerpt) in zip([.80, .31], excerpts):
        notes.text(0, y, f"{tag}   {score:.2f} bits/token", weight="bold", va="top")
        notes.text(.20, y, textwrap.fill(excerpt, 86), va="top", fontsize=10)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.directory).savefig(args.output, metadata={"Date": None})
