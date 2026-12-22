"""Compare paired panels from disk without sampling."""

import argparse
import math
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from tinker_workflows.experiments.results import load_results

from .plot import GROUPS, grouped
from .schema import DifficultyResult, results_dir, results_path

SERIES = {
    "inkling": ("Inkling 2 Mini", "#087f75", "o"),
    "nemotron": ("Nemotron 3.5 Lightning 30B", "#ce5915", "^"),
    "gpt-oss": ("GPT-OSS-120B", "#6950b4", "s"),
    "glm": ("GLM-5.3", "#2366a6", "D"),
}


LARGE = {
    "inkling": SERIES["inkling"],
    "glm": SERIES["glm"],
    "glm-flash": ("GLM-5.3 Flash", "#788cc6", "s"),
    "kimi26": ("Kimi K2.6", "#bc5215", "^"),
    "kimi31": ("Kimi K3.1 Pro", "#792181", "P"),
}


def summarize(group):
    hits = [r.first_correct_token for r in group if r.first_correct_token is not None]
    return (
        mean(r.final_correct for r in group),
        mean(r.instant_correct for r in group),
        median(hits) if hits else math.nan,
        median(-r.total_logprob / r.completion_tokens / math.log(2) for r in group),
    )


def compare(target: Path, series=SERIES, *, archived=False):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    fig.subplots_adjust(top=.81, bottom=.10, hspace=.46, wspace=.22)
    reference = None
    for name, (label, color, marker) in series.items():
        rows = load_results(results_path(name, archived=archived), DifficultyResult)
        groups = grouped(rows)
        ids = {(r.group, r.eval_index) for r in rows}
        if reference is not None and ids != reference:
            raise ValueError(f"{name} uses a different panel")
        reference = ids
        for ax, values in zip(axes.flat, zip(*map(summarize, groups)), strict=True):
            ax.plot(range(5), values[:5], color=color, marker=marker, label=label)
            ax.plot([5, 6], values[5:], color=color, marker=marker, ls="none")

    titles = ["Reasoning accuracy", "Instant accuracy",
              "Median tokens to first correct visible box", "Median mean surprisal (bits per token)"]
    for i, (ax, title) in enumerate(zip(axes.flat, titles)):
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.axvspan(4.5, 6.45, color="#eff4f9", zorder=-2)
        ax.set_xlim(-.4, 6.45)
        ax.set_xticks(range(7), GROUPS)
        ax.grid(axis="y", alpha=.22)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        if i < 2:
            ax.set_ylim(-.04, 1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        else:
            ax.set_ylim(bottom=0)
    fig.text(.125, .937, "How does math difficulty change the way models answer?",
             fontsize=19, weight="bold", color="#172e44")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=len(series), loc="upper center",
               bbox_to_anchor=(.5, .925), frameon=False)
    fig.text(.125, .025, "25 questions per MATH-500 level   •   30 AIME 2026   •   33 HMMT Feb 2026   •   One draw per mode   •   T = 1")
    fig.savefig(target, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true", help="Compare Inkling with both GLM and Kimi pairs")
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    large = args.large
    target = results_dir(archived=args.archived) / ("large.png" if large else "comparison.png")
    compare(target, LARGE if large else SERIES, archived=args.archived)
