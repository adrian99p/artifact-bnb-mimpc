"""Shared style of the figures: fonts, sizes, palette and saving. Importing it sets the style."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.ticker import FuncFormatter

FIGURES = Path(__file__).resolve().parents[3] / "results" / "figures"
COLUMN, PAGE = 3.4, 7.0        # Column and full page width [in]

# Palette
BLUE, LIGHT_BLUE, ORANGE, GREEN, RED, PURPLE = "#2a78d6", "#9cc3ef", "#eb6834", "#1baf7a", "#e34948", "#8a5cc7"
INK, DARK, GRAY, LIGHT, ZONE = "#0b0b0b", "#52514e", "#8a8984", "#d9d7d2", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "lines.linewidth": 1.4,
    "lines.markersize": 3,
    "grid.color": LIGHT,
    "grid.linewidth": 0.5,
    "figure.constrained_layout.use": True,
    "savefig.dpi": 300,
})


def save(fig: plt.Figure, filename: str) -> None:
    """Save fig in results/figures at its exact size, without a creation date, so that the same data gives the same
    file."""
    path = FIGURES / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Saved {path}")


def title(ax: plt.Axes, k: int, text: str, **kwargs) -> None:
    """Panel title '(a) text' on the left; k is the panel's index."""
    ax.set_title(f"({chr(ord('a') + k)}) {text}", loc="left", **kwargs)


def log_axis(axis) -> None:
    """Log scale with plain tick labels (1, 10, 100) on axis (ax.xaxis or ax.yaxis)."""
    (axis.axes.set_xscale if axis is axis.axes.xaxis else axis.axes.set_yscale)("log")
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def box(ax: plt.Axes, x: float, values: np.ndarray, color: str, fill: float = 0.25, width: float = 0.55) -> None:
    """One box of values without fliers; fill is the face opacity (0: hollow)."""
    ax.boxplot(values, positions=[x], widths=width, patch_artist=True, showfliers=False,
               boxprops=dict(facecolor=to_rgba(color, fill), edgecolor=color, linewidth=0.9),
               medianprops=dict(color=INK, linewidth=1.1), whiskerprops=dict(color=color, linewidth=0.8),
               capprops=dict(color=color, linewidth=0.8))
