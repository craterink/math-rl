"""Shared visual styling for experiment figures."""

from collections.abc import Iterable
from random import Random

TEXT = "#272624"
GRID = "#E9E7E3"
PURPLE = "#8175CC"
TERRACOTTA = "#C97A60"
GRAY = "#85848C"

PLOT_STYLE = {
    "font.sans-serif": ["Avenir Next", "DejaVu Sans"],
    "font.size": 12,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.titlesize": 14,
    "axes.titlepad": 12,
    "axes.labelsize": 11,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#777571",
    "grid.color": GRID,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 7,
    "ytick.major.pad": 7,
    "figure.titlesize": 18,
    "figure.titleweight": "semibold",
    "legend.frameon": False,
    "savefig.dpi": 180,
}


def jitter_positions(positions: Iterable[float], *, max_offset: float = .25, seed: int = 0) -> list[float]:
    """Spread overlapping points with reproducible uniform offsets."""
    rng = Random(seed)
    return [position + rng.uniform(-max_offset, max_offset) for position in positions]
