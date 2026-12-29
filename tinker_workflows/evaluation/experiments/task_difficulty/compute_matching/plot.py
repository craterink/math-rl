"""Compare reasoning length, per-token surprisal and N-token predictions on the L5 panel."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from tinker_workflows.experiments.plotting_utils import PLOT_STYLE, PURPLE, TERRACOTTA, TEXT
from tinker_workflows.experiments.results import load_results

from .schema import InterruptionProbeResult


def problem_medians(rows: list[InterruptionProbeResult]) -> list[tuple[float, float]]:
    # Give each problem equal weight even when different numbers of draws succeeded.
    solved = defaultdict(list)
    for row in rows:
        if row.correct and not row.capped:
            solved[row.eval_index].append(row)
    return [(median(r.thinking_tokens for r in draws), median(r.thinking_surprisal for r in draws))
            for draws in solved.values()]


def prediction_accuracy(rows: list[InterruptionProbeResult]) -> dict[int, float]:
    # Include every attempt, even when the uninterrupted answer was wrong.
    outcomes = defaultdict(list)
    for row in rows:
        for probe in row.probes:
            outcomes[probe.budget].append(probe.correct)
    return {budget: mean(outcomes[budget]) for budget in sorted(outcomes)}


def plot(rows: list[InterruptionProbeResult], output_dir: Path) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[row.group].append(row)
    target, = (name for name in groups if name in ("L5", "HMMT"))
    order = ["L1", "l1_arithmetic", "l1_composition", "GSM8K", "gsm8k_composition", target]
    labels = {
        "L1": "MATH L1", "l1_arithmetic": f"L1 + {groups['l1_arithmetic'][0].extension_size}",
        "l1_composition": f"L1 × {groups['l1_composition'][0].extension_size}", "GSM8K": "GSM8K",
        "gsm8k_composition": f"GSM8K × {groups['gsm8k_composition'][0].extension_size}", target: target,
    }
    colors = dict(zip(order, (TEXT, "#176FA1", PURPLE, TEXT, TERRACOTTA, "#008475"), strict=True))

    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        # Align both measurements by group. Each dot summarizes one solved problem.
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
        axes[0].set_xscale("log")
        axes[0].set_title("Reasoning length (tokens, log scale)")
        axes[1].set_title("Mean surprisal (bits per reasoning token)")
        axes[0].set_yticks(range(len(order)), [labels[g] for g in order])
        axes[0].invert_yaxis()
        for y, group in enumerate(order):
            lengths, surprisals = zip(*problem_medians(groups[group]))
            for ax, values, fmt in zip(axes, (lengths, surprisals), (",.1f", ".2f"), strict=True):
                ax.scatter(values, [y] * len(values), color=colors[group], alpha=.4)
                ax.scatter(median(values), y, color=colors[group], marker="D")
                ax.text(1.02, y, format(median(values), fmt), transform=ax.get_yaxis_transform(), va="center")
        fig.legend(
            handles=[
                axes[0].scatter([], [], color=TEXT, alpha=.4, label="One problem"),
                axes[0].scatter([], [], color=TEXT, marker="D", label="Group median (also shown numerically)"),
            ],
            loc="outside lower center", ncols=2,
        )
        fig.savefig(output_dir / "reasoning_surprisal.png")
        plt.close(fig)

        # Connect raw rates for each extension, its own baseline and the same natural target.
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(13, 4), layout="constrained")
        arms = ("l1_arithmetic", "l1_composition", "gsm8k_composition")
        for ax, arm, baseline in zip(axes, arms, ("L1", "L1", "GSM8K"), strict=True):
            for group in (baseline, target, arm):
                scores = prediction_accuracy(groups[group])
                ax.plot([f"{n:,}" for n in scores], list(scores.values()), marker="o", color=colors[group],
                        ls="--" if group == baseline else "-", label=labels[group])
            ax.tick_params(axis="x", labelrotation=45, labelsize=10)
            ax.legend(loc="best", fontsize=10)
            ax.set_title(labels[arm])
        axes[0].set_ylabel("N-token prediction accuracy")
        axes[0].yaxis.set_major_formatter(PercentFormatter(1))
        fig.supxlabel("Reasoning tokens available (N)")
        fig.savefig(output_dir / "prediction_accuracy.png")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    plot(load_results(args.results, InterruptionProbeResult), args.results.parent)
