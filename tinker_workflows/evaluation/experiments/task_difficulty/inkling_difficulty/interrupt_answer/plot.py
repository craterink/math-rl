"""Plot forced-answer accuracy at each thinking-token cutoff."""

from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from tinker_workflows.experiments.plotting_utils import PLOT_STYLE
from tinker_workflows.experiments.results import load_results

from .schema import InterruptAnswerResult, OUTPUT


def plot(rows: list[InterruptAnswerResult], output_dir: Path) -> None:
    # Read the benchmark groups and cutoffs in order from the saved results.
    groups = list(dict.fromkeys(row.group for row in rows))
    budgets = sorted({row.budget for row in rows})
    positions = range(len(budgets))

    # Compare each group's accuracy on the same questions across cutoffs.
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for group in groups:
            group_rows = [row for row in rows if row.group == group]
            accuracy = [mean(row.correct for row in group_rows if row.budget == budget) for budget in budgets]
            ax.plot(positions, accuracy, marker="o", label=group)

        # Use evenly spaced cutoff labels to make the early-token changes visible.
        ax.set_xticks(positions, [f"{budget:,}" for budget in budgets])
        ax.set_xlabel("Thinking-token cutoff")
        ax.set_ylabel("Forced-answer accuracy")
        ax.set_title("Accuracy after interrupting reasoning")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        fig.legend(loc="outside right center")
        fig.savefig(output_dir / "forced_answer_accuracy.png")
        plt.close(fig)


if __name__ == "__main__":
    plot(load_results(OUTPUT, InterruptAnswerResult), Path(__file__).resolve().parent)
