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
from ..inkling_difficulty.interrupt_answer.schema import InterruptAnswerResult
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


def accuracy_at_128(rows: list[DifficultyResult], probes: list[InterruptAnswerResult]) -> list[float]:
    # The cutoff is a reasoning budget, independent of the visible answer allowance.
    selected = [probe for probe in probes if probe.budget == 128]
    by_question = {(p.group, p.eval_index): p.correct for p in selected}
    if len(selected) != len(rows) or by_question.keys() != {(r.group, r.eval_index) for r in rows}:
        raise ValueError("Expected one 128-token prediction for each question in the sweep")
    return [mean(by_question[r.group, r.eval_index] for r in group) for group in grouped(rows)]


def plot(rows: list[DifficultyResult], output_dir: Path, *, interrupted: list[float] | None = None) -> None:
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
            ("first_correct_token.png", "Reasoning length · tokens to first correct answer", "Generated tokens", False, lambda row: row.first_correct_token),
            ("mean_surprisal.png", "Mean per-token surprisal", "Bits per completion token", True, lambda row: -row.total_logprob / (row.completion_tokens * math.log(2))),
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
        ax.set_title("Inkling 2 Mini · Final answer accuracy" if interrupted is not None else "Final answer accuracy")
        ax.set_ylabel("Share of questions correct")
        conditions = [
            ([mean(r.final_correct for r in group) for group in groups], PURPLE, "Reasoning", "o"),
            ([mean(r.instant_correct for r in group) for group in groups], TERRACOTTA, "Instant", "D"),
        ]
        if interrupted is not None:
            conditions.insert(1, (interrupted, "#008171", "128-token interruption", "s"))
        for accuracy, color, label, marker in conditions:
            ax.plot(group_positions[:math_count], accuracy[:math_count], marker=marker, color=color, label=label)
            ax.scatter(group_positions[math_count:], accuracy[math_count:], marker=marker, color=color)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if interrupted is None:
            ax.legend(ncol=len(conditions), loc="best")
        else:
            fig.legend(ncol=3, loc="outside lower center")
        # Export the accuracy figure.
        fig.savefig(output_dir / ("answer_accuracy_128.png" if interrupted is not None else "answer_accuracy.png"))
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--results-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--interrupt-results", type=Path, help="Add the Inkling 128-token interruption condition")
    args = parser.parse_args()
    model = args.model
    source = results_path(model, args.results_dir)
    target = source.parent / "figures"
    target.mkdir(parents=True, exist_ok=True)
    rows = load_results(source, DifficultyResult)
    interrupted = None
    if args.interrupt_results:
        if model != "inkling":
            parser.error("The interruption sweep uses Inkling 2 Mini")
        interrupted = accuracy_at_128(rows, load_results(args.interrupt_results, InterruptAnswerResult))
    plot(rows, target, interrupted=interrupted)
