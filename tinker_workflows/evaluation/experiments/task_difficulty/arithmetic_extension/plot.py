"""Plot observed forced-answer accuracy at each thinking budget."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from tinker_workflows.experiments.plotting_utils import PLOT_STYLE, PURPLE, TERRACOTTA, TEXT
from tinker_workflows.experiments.results import load_results

from ..compute_matching.schema import InterruptionProbeResult
from .schema import results_path


def plot(rows: list[InterruptionProbeResult], output_dir: Path) -> None:
    # Average all draws at each budget, including incorrect and capped completions.
    groups: dict[str, list[InterruptionProbeResult]] = defaultdict(list)
    for row in rows:
        groups[row.group].append(row)
    budgets = [probe.budget for probe in rows[0].probes]
    accuracy = {}
    for group, records in groups.items():
        if len({(row.eval_index, row.draw) for row in records}) != len(records):
            raise ValueError(f"Duplicate draws for {group}")
        if any([probe.budget for probe in row.probes] != budgets for row in records):
            raise ValueError(f"Inconsistent probe budgets for {group}")
        accuracy[group] = [mean(row.probes[i].correct for row in records) for i in range(len(budgets))]

    # Show the same unmodified L1 baseline in both comparisons.
    operations = {row.group: row.extension_size for row in rows}
    labels = {
        group: f"L1 + {operations[group]}" if group in ("Short", "Long") else group
        for group in groups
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
            ticks = [f"{budget // 1024}k" if budget >= 1024 else str(budget) for budget in budgets]
            ax.set_xticks(range(len(budgets)), ticks)
            for group in selection:
                line, = ax.plot(accuracy[group], marker="o", color=colors[group], ls="--" if group == "L1" else "-")
                legend[labels[group]] = line
        fig.legend(legend.values(), legend.keys(), loc="outside lower center", ncol=len(legend))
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
    plot(load_results(source, InterruptionProbeResult), source.parent)
