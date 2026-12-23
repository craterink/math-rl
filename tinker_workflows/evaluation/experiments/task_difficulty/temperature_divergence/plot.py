"""Plot temperature divergence and final accuracy for the full question panel."""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from tinker_workflows.experiments.plotting_utils import PLOT_STYLE, TEXT
from tinker_workflows.experiments.results import load_results

from .schema import TemperatureResult, results_path


GROUPS = ("L1", "L2", "L3", "L4", "L5", "AIME", "HMMT")


def sustained_threshold(temperatures: Sequence[float], rates: Sequence[float], fraction: float = .8) -> float | None:
    """First measured temperature where the rate stays above the given fraction."""
    return next((temperature for i, temperature in enumerate(temperatures) if min(rates[i:]) >= fraction), None)


def plot(rows: list[TemperatureResult], output_dir: Path) -> None:
    grouped: dict[tuple[str, float], list[TemperatureResult]] = defaultdict(list)
    for row in rows:
        grouped[row.group, row.temperature].append(row)
    grid = sorted({row.temperature for row in rows})
    divergence = np.full((len(GROUPS), len(grid)), np.nan)
    accuracy = divergence.copy()

    # Summarize each measured group-temperature cell; unmeasured cells remain blank.
    for i, group in enumerate(GROUPS):
        for j, temperature in enumerate(grid):
            attempts = grouped.get((group, temperature))
            if attempts:
                divergence[i, j] = mean(row.diverged_by() for row in attempts)
                accuracy[i, j] = mean(row.correct for row in attempts)

    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        for values, title, filename, colors in (
            (divergence, "Share of outputs flagged for script drift or repetition", "sweep.png",
             ["#f4f7fa", "#ffcf8b", "#c55326", "#7c213f"]),
            (accuracy, "Share of correct final answers", "answers.png",
             ["#f4f7fa", "#9edcd1", "#0c807e", "#114669"]),
        ):
            fig, ax = plt.subplots(figsize=(12, 4.8), layout="constrained")
            ax.imshow(values, cmap=LinearSegmentedColormap.from_list("rates", colors), vmin=0, vmax=1, aspect="auto")
            ax.grid(False)
            for (i, j), value in np.ndenumerate(values):
                if np.isfinite(value):
                    ax.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=11,
                            color="white" if value > .60 else TEXT)

            # Outline the first sustained 80% divergence threshold for each measured group.
            if filename == "sweep.png":
                for i, row in enumerate(values):
                    measured = [(temperature, float(rate)) for temperature, rate in zip(grid, row) if np.isfinite(rate)]
                    temperatures, rates = zip(*measured)
                    threshold = sustained_threshold(temperatures, rates)
                    if threshold is not None:
                        ax.add_patch(Rectangle((grid.index(threshold) - .47, i - .46), .94, .92,
                                               fill=False, edgecolor=TEXT, linewidth=2))

            ax.set_yticks(range(len(GROUPS)), GROUPS)
            ax.set_xticks(range(len(grid)), [str(temperature) for temperature in grid])
            ax.set_xlabel("Sampling temperature")
            ax.spines[:].set_visible(False)
            ax.set_title(title, loc="left")
            fig.savefig(output_dir / filename)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="inkling")
    args = parser.parse_args()
    output = results_path(args.model)
    plot(load_results(output, TemperatureResult), output.parent)


if __name__ == "__main__":
    main()
