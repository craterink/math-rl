"""Plot observed forced-answer accuracy and monotone T80 estimates."""
from __future__ import annotations

import argparse
from collections import defaultdict
from math import log2
from pathlib import Path
from statistics import mean, median
from collections.abc import Sequence

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from tinker_workflows.evaluation.metrics import monotone_fit, tokens_to_fraction_accuracy
from tinker_workflows.experiments.plotting_utils import PLOT_STYLE, PURPLE, TERRACOTTA, TEXT
from tinker_workflows.experiments.results import load_results

from ..compute_matching.schema import ComputeResult
from .schema import results_path


def summarize(rows: Sequence[ComputeResult]) -> dict[str, tuple[list[int], list[float], float, float]]:
    groups: dict[str, list[ComputeResult]] = defaultdict(list)
    for row in rows:
        groups[row.group].append(row)
    summary = {}
    for group, records in groups.items():
        budgets = [probe.budget for probe in records[0].probes]
        if len({(row.eval_index, row.draw) for row in records}) != len(records):
            raise ValueError(f"Duplicate draws for {group}")
        if any([probe.budget for probe in row.probes] != budgets for row in records):
            raise ValueError(f"Inconsistent probe budgets for {group}")
        accuracy = [mean(row.probes[index].correct for row in records) for index in range(len(budgets))]
        per_question: dict[int, list[ComputeResult]] = defaultdict(list)
        for row in records:
            if row.correct and not row.capped:
                per_question[row.eval_index].append(row)
        length = median(median(row.completion_tokens for row in draws) for draws in per_question.values())
        surprisal = median(median(row.thinking_surprisal for row in draws) for draws in per_question.values())
        summary[group] = (budgets, accuracy, length, surprisal)
    return summary


def plot(rows: list[ComputeResult], output_dir: Path) -> None:
    summary = summarize(rows)
    operations = {row.group: row.extension_size for row in rows}
    labels = {
        group: f"L1 + {operations[group]}" if group in ("Short", "Long") else group
        for group in summary
    }
    colors = {"L1": TEXT, "Short": "#397fa8", "Long": PURPLE, "L5": "#00806d", "HMMT": TERRACOTTA}
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
        legend = {}
        for ax, selection, title in zip(axes, (("L1", "Short", "L5"), ("L1", "Long", "HMMT")),
                                        ("Shorter solutions", "Longer solutions"), strict=True):
            ax.set_title(title)
            ax.set_xlabel("Thinking tokens available")
            ax.set_ylim(-.03, 1.05)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            for group in selection:
                budgets, raw, _, _ = summary[group]
                positions = range(len(budgets))
                ax.set_xticks(positions, [f"{budget // 1024}k" if budget >= 1024 else str(budget) for budget in budgets])
                fitted = monotone_fit(raw)
                threshold = tokens_to_fraction_accuracy(budgets, raw, fraction=.8)
                label = labels[group] if threshold is None else f"{labels[group]} · T80 {threshold:,.0f}"
                line, = ax.plot(positions, fitted, color=colors[group], label=label, ls="--" if group == "L1" else "-")
                legend[group] = line
                ax.scatter(positions, raw, color=colors[group], zorder=3)
                if threshold is not None:
                    position = threshold / budgets[1] if threshold <= budgets[1] else log2(threshold / budgets[1]) + 1
                    ax.scatter(position, .8 * raw[-1], color=colors[group], marker="D", zorder=4)
        fig.legend(legend.values(), [line.get_label() for line in legend.values()], loc="outside lower center", ncol=len(legend))
        axes[0].set_ylabel("Forced-answer accuracy")
        fig.suptitle("Inkling 2 Mini · How soon can we recover the answer?")
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / "answer_recovery.png")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="inkling")
    args = parser.parse_args()
    source = results_path(args.model)
    plot(load_results(source, ComputeResult), source.parent)
