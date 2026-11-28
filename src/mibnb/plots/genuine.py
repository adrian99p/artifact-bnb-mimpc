"""Figure 2: bound propagation on the soft-wall example."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from mibnb.plots.style import BLUE, DARK, LIGHT, LIGHT_BLUE, ORANGE, PAGE, RED, ZONE

# Colours of the classes INTEGRAL, ARTIFACT, GENUINE, FIXED of scripts/2_genuine.py
CLASSES = {"Integral": "white", "Artifact": LIGHT_BLUE, "Genuine": ORANGE, "Fixed by propagation": LIGHT}


def _binaries(ax: plt.Axes, delta: np.ndarray, classes: np.ndarray, p0s: np.ndarray, title: str) -> None:
    """Value of each binary (stages in columns, initial positions in rows), coloured by its class."""
    rows, stages = classes.shape
    ax.pcolormesh(np.arange(stages + 1) - 0.5, np.arange(rows + 1) - 0.5, classes, edgecolors=DARK, linewidth=0.4,
                  cmap=ListedColormap(list(CLASSES.values())), norm=BoundaryNorm(np.arange(-0.5, 4.5), 4))
    for (row, stage), value in np.ndenumerate(delta):
        ax.text(stage, row, f"{abs(value):.2f}".rstrip("0").rstrip("."), ha="center", va="center", fontsize=5.5,
                color="white" if classes[row, stage] == 2 else DARK)
    ax.axhline(np.sum(p0s < 0) - 0.5, color=RED, lw=1.4)
    count = lambda k: int(np.sum(classes == k))
    ax.set(xticks=range(stages), yticks=range(rows), yticklabels=[f"${p0:g}$" for p0 in p0s], xlabel=r"Stage $i$")
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_title(f"{title}\n{count(1)} artifact, {count(2)} genuine", linespacing=1.3)


def propagation_example(returned: tuple, propagated: tuple, p0s: np.ndarray, K: float, P_MAX: float,
                        p_slice: float) -> plt.Figure:
    """(a) Relaxation of one stage, (b) root binaries as returned and (c) with propagation, as (delta, classes)."""
    fig = plt.figure(figsize=(PAGE + 0.2, 2.6))
    left_fig, right_fig = fig.subfigures(1, 2, width_ratios=[1.25, 2], wspace=0.02)

    ax = left_fig.subplots()
    ax.axvspan(0, P_MAX, color=RED, alpha=0.09, lw=0, zorder=0)
    ax.text(P_MAX / 2, 1.07 * K * P_MAX, "wall", color=RED, ha="center", va="center")
    ax.add_patch(Polygon([(-P_MAX, 0), (0, 0), (P_MAX, K * P_MAX)], closed=True, facecolor=ZONE, edgecolor=DARK,
                         lw=1.6, zorder=1))
    ax.plot([-P_MAX, 0, P_MAX], [0, 0, K * P_MAX], color="black", lw=3, solid_capstyle="butt",
            solid_joinstyle="miter", zorder=3)
    top = K * (P_MAX + p_slice) / 2
    ax.plot([p_slice, p_slice], [0, top], color=ORANGE, lw=2, solid_capstyle="butt", zorder=4)
    ax.plot(p_slice, 0, "o", color=BLUE, ms=4.5, zorder=5)
    ax.annotate("force without\ncontact", (p_slice, top), (p_slice + 1.2, top + 2.6), ha="center", va="bottom",
                color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.7, shrinkA=1, shrinkB=1))
    ax.set(xlim=(-1.06 * P_MAX, 1.06 * P_MAX), ylim=(-0.07 * K * P_MAX, 1.13 * K * P_MAX),
           xticks=np.arange(-P_MAX, P_MAX + 1, 5), xlabel=r"Position $p_i$", ylabel=r"Contact force $\chi_i$")
    ax.set_title("(a) Relaxation of one stage")
    left_fig.legend(
        handles=[Patch(facecolor=ZONE, edgecolor=DARK, lw=1.6, label="Relaxed set"),
                 Line2D([], [], color="black", lw=3, label="Integral points"),
                 Line2D([], [], color=ORANGE, lw=2,
                        label=rf"$p_i = {p_slice:g}$: $\chi_i \in [0, {top:g}]$"),
                 Line2D([], [], color=BLUE, lw=0, marker="o", ms=4.5,
                        label=rf"$p_i = {p_slice:g}$, $\delta_i = 0$: $\chi_i = 0$")],
        loc="outside upper center", ncols=2, handlelength=1.0, handletextpad=0.4, columnspacing=0.6)

    ax_returned, ax_propagated = right_fig.subplots(1, 2, sharey=True)
    _binaries(ax_returned, *returned, p0s, "(b) As returned")
    ax_returned.set_ylabel(r"Initial position $\hat p$")
    _binaries(ax_propagated, *propagated, p0s, "(c) + Propagation")
    right_fig.legend(handles=[Patch(facecolor=color, edgecolor=DARK, lw=0.4, label=label)
                              for label, color in CLASSES.items()],
                     loc="outside upper center", ncols=4, handlelength=0.9, handletextpad=0.4, columnspacing=1.0)
    return fig
