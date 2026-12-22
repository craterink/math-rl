"""Render the paired comparison from validated per-question measurements."""

import argparse
import math
from collections.abc import Callable
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from tinker_workflows.experiments.plotting_utils import (
    GRAY, GRID, PLOT_STYLE, PURPLE, TERRACOTTA, TEXT, jitter_positions,
)
from tinker_workflows.experiments.results import load_results

from tinker_workflows.model_registry import MODEL_PROFILES
from .schema import DifficultyResult, OUTPUT_DIR, results_path

MATH_LEVELS = [f"L{level}" for level in range(1, 6)]
CONTESTS = ["AIME", "HMMT"]
GROUPS = MATH_LEVELS + CONTESTS


def grouped(rows: list[DifficultyResult]) -> list[list[DifficultyResult]]:
    # Group questions in benchmark order and check coverage.
    rows = sorted(rows, key=lambda row: row.eval_index)
    groups = [[row for row in rows if row.group == group] for group in GROUPS]
    if len({row.eval_index for row in rows}) != 188 or list(map(len, groups)) != [25] * 5 + [30, 33]:
        raise ValueError("Expected all 188 distinct questions")

    return groups


def plot(rows: list[DifficultyResult], output_dir: Path) -> None:
    groups = grouped(rows)
    # Reuse the same jittered question positions across the scatter panels.
    group_positions = range(len(GROUPS))
    math_count = len(MATH_LEVELS)
    jitter_width = .25
    positions = jitter_positions(
        (x for x, group in enumerate(groups) for _ in group), max_offset=jitter_width,
    )

    # Set up the shared axes and figure layout.
    with plt.rc_context(PLOT_STYLE):
        figures = [plt.subplots(figsize=(8, 4.5), layout="constrained") for _ in range(3)]
        for _, ax in figures:
            ax.set_xticks(group_positions, GROUPS)
            ax.set_xlim(-.5, len(GROUPS) - .5)
            ax.axvline(math_count - .5, color=GRID, zorder=0)

        # Plot each reasoning measurement with its group median.
        metrics: list[tuple[str, str, str, bool, Callable[[DifficultyResult], float | None]]] = [
            ("first_correct_token.png", "Time to first correct answer", "Generated tokens", False, lambda row: row.first_correct_token),
            ("mean_surprisal.png", "Mean surprisal", "Bits per token", True, lambda row: -row.total_logprob / (row.completion_tokens * math.log(2))),
        ]
        styles = [
            (PURPLE, "o", "Correct final answer"),
            (TERRACOTTA, "x", "Incorrect or missing"),
            (GRAY, "^", "Capped and incorrect"),
        ]
        for (fig, ax), (filename, title, units, show_outcomes, metric) in zip(figures, metrics):
            point_positions = iter(positions)
            visible_styles = set()
            ax.set_title(title)
            ax.set_ylabel(units)
            for x, group in enumerate(groups):
                values = []
                for row in group:
                    point_x = next(point_positions)
                    value = metric(row)
                    if value is None:
                        continue
                    values.append(value)
                    style_index = 0 if not show_outcomes or row.final_correct else 2 if row.capped else 1
                    visible_styles.add(style_index)
                    color, marker, _ = styles[style_index]
                    ax.scatter(point_x, value, color=color, marker=marker, alpha=.7)
                if values:
                    ax.hlines(median(values), x - jitter_width, x + jitter_width, color=TEXT)
            handles = [
                Line2D([], [], color=color, marker=marker, ls="", label=label)
                for index, (color, marker, label) in enumerate(styles) if show_outcomes and index in visible_styles
            ]
            handles.append(Line2D([], [], color=TEXT, label="Median"))
            ax.legend(handles=handles, ncol=min(2, len(handles)), loc="best")
            fig.savefig(output_dir / filename)
            plt.close(fig)

        # Compare reasoning and instant-answer accuracy.
        fig, ax = figures[-1]
        ax.set_title("Final answer accuracy")
        ax.set_ylabel("Share of questions correct")
        conditions = [
            (lambda row: row.final_correct, PURPLE, "Reasoning", "o"),
            (lambda row: row.instant_correct, TERRACOTTA, "Instant", "D"),
        ]
        for metric, color, label, marker in conditions:
            accuracy = [mean(metric(row) for row in group) for group in groups]
            ax.plot(group_positions[:math_count], accuracy[:math_count], marker=marker, color=color, label=label)
            ax.scatter(group_positions[math_count:], accuracy[math_count:], marker=marker, color=color)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(ncol=len(conditions), loc="best")
        # Export the accuracy figure.
        fig.savefig(output_dir / "answer_accuracy.png")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--results-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    model = args.model
    source = results_path(model, args.results_dir)
    target = source.parent / "figures"
    target.mkdir(parents=True, exist_ok=True)
    plot(load_results(source, DifficultyResult), target)
