"""Plot temperature response curves before and after thinking-length matching."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from tinker_workflows.experiments.plotting_utils import PLOT_STYLE, PURPLE, TERRACOTTA
from tinker_workflows.experiments.results import load_results

from .analysis import Outcome, compare_panels, outcome_matrix, paired_difference, reference_surprisal
from .baselines import LengthResult, baselines_path
from .schema import TemperatureResult, results_path


def plot_matched(
    rows: list[TemperatureResult], baselines: list[LengthResult], output_dir: Path, *, tolerance: float = .05,
) -> None:
    comparisons = compare_panels(rows, baselines, tolerance=tolerance)
    # Only the shared grid can compare all difficulty groups.
    groups = {row.group for row in rows}
    shared = sorted(set.intersection(*({row.temperature for row in rows if row.group == group} for group in groups)))
    output_dir.mkdir(parents=True, exist_ok=True)

    outcomes: tuple[tuple[str, str, Outcome, list[float]], ...] = (
        ("matched.png", "Share with script drift or repetition", lambda row: row.diverged_by(),
         [temperature for temperature in shared if temperature >= 1.3]),
        ("matched_accuracy.png", "Final answer accuracy", lambda row: row.correct, shared),
    )
    with plt.rc_context(PLOT_STYLE):
        for filename, ylabel, outcome, temperatures in outcomes:
            fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True, sharey=True, layout="constrained")
            for row_axes, matched in zip(axes, comparisons, strict=True):
                comparison = matched.comparison
                # Use the original groups on the left and the nonoverlapping matched pairs on the right.
                for ax, cohorts, title in zip(
                    row_axes, ((matched.left, matched.right), matched.matched),
                    ("All questions", f"{len(matched.pairs)} matched pairs"), strict=True,
                ):
                    for ids, label, color, marker in zip(
                        cohorts, (comparison.left_label, comparison.right_label),
                        (PURPLE, TERRACOTTA), ("o", "s"), strict=True,
                    ):
                        matrix = outcome_matrix(rows, ids, temperatures, outcome)
                        ax.plot(temperatures, matrix.mean(axis=0), marker=marker, color=color,
                                label=f"{label} (n={len(ids)})")
                    ax.set_title(f"{comparison.title} · {title}", loc="left")
                    ax.set_ylim(-.03, 1.05)
                    ax.yaxis.set_major_formatter(PercentFormatter(1))
                    ax.legend(loc="best", fontsize=10)
                    ax.set_xticks(temperatures, [str(value) for value in temperatures])
                row_axes[0].set_ylabel(ylabel)
            axes[-1, 0].set_xlabel("Sampling temperature")
            axes[-1, 1].set_xlabel("Sampling temperature")
            fig.suptitle(f"Temperature response · matched within {tolerance:.0%} on thinking length")
            fig.savefig(output_dir / filename)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="inkling")
    parser.add_argument("--tolerance", type=float, default=.05)
    args = parser.parse_args()
    output = results_path(args.model)
    rows = load_results(output, TemperatureResult)
    baselines = load_results(baselines_path(args.model), LengthResult)
    plot_matched(rows, baselines, output.parent, tolerance=args.tolerance)
    for matched in compare_panels(rows, baselines, tolerance=args.tolerance):
        divergence = paired_difference(
            rows, matched.pairs, (1.4, 1.5, 1.6, 1.8, 2.0), lambda row: row.diverged_by(),
        )
        accuracy = paired_difference(
            rows, matched.pairs, (1.3, 1.4, 1.5, 1.6, 1.8), lambda row: row.correct, seed=354,
        )
        print(matched.comparison.title, "divergence difference:", divergence, "accuracy difference:", accuracy)
        print("Reference bits/token", "all:", reference_surprisal(rows, matched.left),
              reference_surprisal(rows, matched.right),
              "matched:", *(reference_surprisal(rows, ids) for ids in matched.matched))


if __name__ == "__main__":
    main()
