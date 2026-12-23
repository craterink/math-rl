"""Compare calibrated arithmetic, MATH composition and GSM8K composition studies."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from tinker_workflows.evaluation.metrics import tokens_to_fraction_accuracy
from tinker_workflows.experiments.plotting_utils import PLOT_STYLE, PURPLE, TERRACOTTA, TEXT
from tinker_workflows.experiments.results import load_results
from tinker_workflows.model_registry import MODEL_PROFILES

from ..arithmetic_extension.schema import results_path as arithmetic_path
from ..composition.schema import results_path as composition_path
from .schema import ComputeResult
from .summary import summarize


def plot(arithmetic: list[ComputeResult], math: list[ComputeResult], gsm: list[ComputeResult],
         model: str, target: str, output: Path) -> None:
    short_or_long = "Short" if target == "L5" else "Long"
    size = next(row.extension_size for row in arithmetic if row.group == short_or_long)
    def composition_label(rows: list[ComputeResult], name: str) -> str:
        sizes = sorted({row.extension_size for row in rows if row.group == "Composition"})
        count = str(sizes[0]) if len(sizes) == 1 else f"{sizes[0]}–{sizes[-1]}"
        return f"{count} × {name}"

    groups = [
        ("MATH L1", [row for row in arithmetic if row.group == "L1"], TEXT),
        (f"L1 + {size} arithmetic updates", [row for row in arithmetic if row.group == short_or_long], "#397fa8"),
        (composition_label(math, "MATH L1"), [row for row in math if row.group == "Composition"], "#397fa8"),
        ("GSM8K", [row for row in gsm if row.group == "Original"], PURPLE),
        (composition_label(gsm, "GSM8K"), [row for row in gsm if row.group == "Composition"], PURPLE),
        (target, [row for row in arithmetic if row.group == target], TERRACOTTA),
    ]
    labels, colors, values = [], [], []
    for label, rows, color in groups:
        if not rows:
            raise ValueError(f"Missing result group {label}")
        (budgets, accuracies, length, surprisal), = summarize(rows).values()
        t80 = tokens_to_fraction_accuracy(budgets, accuracies, fraction=.8)
        labels.append(label)
        colors.append(color)
        values.append((length, surprisal, t80))
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True, layout="constrained")
        for index, (ax, title, fmt) in enumerate(zip(axes, (
            "Median completion tokens", "Mean thinking surprisal (bits/token)", "T80 (thinking tokens)"),
            ("%.0f", "%.2f", "%.0f"), strict=True)):
            numbers = [value[index] for value in values]
            bars = ax.barh(labels, [number if number is not None else 0 for number in numbers], color=colors, height=.62)
            ax.bar_label(bars, labels=[fmt % number if number is not None else "N/A" for number in numbers], padding=4)
            ax.set_title(title)
            ax.margins(x=.22)
            ax.grid(axis="y", visible=False)
        axes[0].invert_yaxis()
        fig.suptitle(f"{MODEL_PROFILES[model].model_id.split('/')[-1].split(':')[0]} · Compute-matched problems and answer recovery")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--target", choices=("L5", "HMMT"), default="L5")
    parser.add_argument("--arithmetic-results", type=Path)
    parser.add_argument("--math-results", type=Path)
    parser.add_argument("--gsm-results", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    math_path = args.math_results or composition_path(args.model, "math500", args.target)
    plot(
        load_results(args.arithmetic_results or arithmetic_path(args.model), ComputeResult),
        load_results(math_path, ComputeResult),
        load_results(args.gsm_results or composition_path(args.model, "gsm8k", args.target), ComputeResult),
        args.model, args.target, args.output or math_path.parent / "comparison.png",
    )


if __name__ == "__main__":
    main()
