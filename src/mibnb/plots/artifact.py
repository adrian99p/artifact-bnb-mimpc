"""Figure 1: the one-dimensional example of artifact and genuine fractions."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from mibnb.plots.style import BLUE, DARK, LIGHT, ORANGE, PAGE, RED, ZONE

SLICES = {2.0: (BLUE, "artifact"), 0.0: (ORANGE, "genuine")}
SOLVERS = {
    "gurobi": dict(label="Gurobi QP", color="#b3261e", dashes=(3, 2), zorder=6),
    "highs": dict(label="HiGHS", color="#6250d6"),
    "clarabel": dict(label="Clarabel", color="#eda100"),
    "piqp": dict(label="PIQP", color="#c2378a"),
    "daqp": dict(label="DAQP", color="#1baf7a"),
}
CAPS = dict(solid_capstyle="round", dash_capstyle="round", solid_joinstyle="round", dash_joinstyle="round")


def _axes(ax: plt.Axes) -> None:
    """The obstacle band (the genuine region) and the axes shared by all panels."""
    ax.axvspan(-1, 1, color=RED, alpha=0.09, lw=0, zorder=0)
    ax.text(0, 1.1, "obstacle", color=RED, ha="center", va="center")
    ax.set(xlim=(-5.6, 5.6), ylim=(-0.2, 1.17), xticks=range(-5, 6), yticks=[0, 0.5, 1],
           xlabel=r"Position $x$")


def _solvers(ax: plt.Axes, d1: dict[str, np.ndarray], targets: np.ndarray, title: str) -> None:
    """The d1 each QP solver returns at x* = target, over the integral optima and the artifact and genuine regions."""
    _axes(ax)
    ax.set_xlabel(r"Reference $x^\mathrm{ref}$")    # The swept quantity; the relaxed optimum has x = x^ref
    ax.grid(axis="y", color=ZONE, lw=0.8)
    ax.set_title(title)
    # Integral optima, wide bands under the curves: a curve on them closes the node, a curve off them is branched on
    ax.plot([-5, -1], [1, 1], color=LIGHT, lw=7, solid_capstyle="butt", zorder=2, label="Integral optimum")
    ax.plot([1, 5], [0, 0], color=LIGHT, lw=7, solid_capstyle="butt", zorder=2)
    for x, kind in [(-3, "artifact"), (0, "genuine"), (3, "artifact")]:
        ax.text(x, -0.11, kind, ha="center", va="center", style="italic", color=ORANGE if kind == "genuine" else BLUE)
    for name, style in SOLVERS.items():
        if name in d1:
            # Break the curve where the solver's choice jumps, so the jump is not drawn as a vertical segment
            breaks = np.flatnonzero(np.abs(np.diff(d1[name])) > 0.1) + 1
            ax.plot(np.insert(targets, breaks, np.nan), np.insert(d1[name], breaks, np.nan), **CAPS,
                    **({"zorder": 4} | style))


def artifact_example(returned: dict[str, np.ndarray], completed: dict[str, np.ndarray], targets: np.ndarray,
            M: float) -> plt.Figure:
    """(a) The relaxation's geometry with the optimal sets at an artifact and a genuine target. (b) The d1 returned
    by each QP solver against the target, and (c) the same after artifact completion."""
    fig = plt.figure(figsize=(PAGE + 0.2, 2.5))
    left_fig, right_fig = fig.subfigures(1, 2, width_ratios=[1.4, 2], wspace=0.02)
    left = left_fig.subplots()
    middle, right = right_fig.subplots(1, 2, sharey=True)

    _axes(left)
    left.set_title("(a) Relaxation")
    left.add_patch(Polygon([(-5, 1), (-1, 1), (5, 0), (1, 0)], closed=True, facecolor=ZONE, edgecolor=DARK, lw=1.6,
                           zorder=1))
    for xs, y in (([-5, -1], 1), ([1, 5], 0)):
        left.plot(xs, [y, y], color="black", lw=3, solid_capstyle="butt", zorder=3)
    left.set_ylabel(r"Binary $\delta_1 = 1 - \delta_2$")
    left.text(-3, 1.1, r"$\delta = (1, 0)$: left", ha="center", va="center")
    left.text(3, -0.1, r"$\delta = (0, 1)$: right", ha="center", va="center")
    handles = [Patch(facecolor=ZONE, edgecolor=DARK, lw=1.6, label="Relaxed set"),
               Line2D([], [], color="black", lw=3, label="Integral points")]
    for x, (color, kind) in SLICES.items():
        lo, hi = max(0.0, (1 - x) / M), min(1.0, (M - 1 - x) / M)
        left.plot([x, x], [lo, hi], color=color, lw=2, solid_capstyle="butt", zorder=4)
        handles.append(Line2D([], [], color=color, lw=2,
                              label=rf"$x^\mathrm{{ref}} = {x:g}$: $\delta_1 \in [{lo:.2g}, {hi:.2g}]$ ({kind})"))
    left_fig.legend(handles=handles, loc="outside upper center", ncols=2, handlelength=1.2, handletextpad=0.5,
                    columnspacing=0.8)

    _solvers(middle, returned, targets, "(b) As returned by the QP solver")
    middle.set_ylabel(r"$\delta_1$")
    _solvers(right, completed, targets, "(c) After artifact completion")
    right.tick_params(labelleft=True)
    right_fig.legend(handles=middle.get_legend_handles_labels()[0], loc="outside upper center", ncols=3,
                     handlelength=2.2, columnspacing=1.2)
    return fig
