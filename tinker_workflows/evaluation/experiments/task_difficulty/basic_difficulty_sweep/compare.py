"""Compare paired panels from disk without sampling."""

import argparse
import math
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from tinker_workflows.experiments.plotting_utils import GRID, PLOT_STYLE, PURPLE, TERRACOTTA
from tinker_workflows.experiments.results import load_results

from .plot import GROUPS, grouped
from .schema import DifficultyResult, OUTPUT_DIR, results_path

SERIES = {
    "inkling": ("Inkling 2 Mini", "#528A80", "o"),
    "nemotron": ("Nemotron 3.5 Lightning 30B", TERRACOTTA, "^"),
    "gpt-oss": ("GPT-OSS-120B", PURPLE, "s"),
    "glm": ("GLM-5.3", "#507CA6", "D"),
}


LARGE = {
    "inkling": SERIES["inkling"],
    "glm": SERIES["glm"],
    "glm-flash": ("GLM-5.3 Flash", "#8EA4CB", "s"),
    "kimi26": ("Kimi K2.6", "#B48D55", "^"),
    "kimi31": ("Kimi K3.1 Pro", "#9E5F88", "P"),
}


def summarize(group):
    hits = [r.first_correct_token for r in group if r.first_correct_token is not None]
    return (
        mean(r.final_correct for r in group),
        mean(r.instant_correct for r in group),
        median(hits) if hits else math.nan,
        median(-r.total_logprob / r.completion_tokens / math.log(2) for r in group),
    )


@plt.rc_context(PLOT_STYLE)
def compare(target: Path, series=SERIES, *, results_dir: Path = OUTPUT_DIR):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    fig.subplots_adjust(top=.81, bottom=.10, hspace=.46, wspace=.22)
    reference = None
    for name, (label, color, marker) in series.items():
        rows = load_results(results_path(name, results_dir), DifficultyResult)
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
        ax.set_title(title, loc="left", weight="semibold")
        ax.axvspan(4.5, 6.45, color=GRID, alpha=.35, zorder=-2)
        ax.set_xlim(-.4, 6.45)
        ax.set_xticks(range(7), GROUPS)
        if i < 2:
            ax.set_ylim(-.04, 1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        else:
            ax.set_ylim(bottom=0)
    fig.suptitle("How does math difficulty change the way models answer?", x=.125, y=.965, ha="left")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=len(series), loc="upper center",
               bbox_to_anchor=(.5, .91), fontsize=10)
    fig.text(.125, .025, "25 questions per MATH-500 level   •   30 AIME 2026   •   33 HMMT Feb 2026   •   One draw per mode   •   T = 1")
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true", help="Compare Inkling with both GLM and Kimi pairs")
    parser.add_argument("--results-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    large = args.large
    target = args.results_dir / ("large.png" if large else "comparison.png")
    compare(target, LARGE if large else SERIES, results_dir=args.results_dir)
