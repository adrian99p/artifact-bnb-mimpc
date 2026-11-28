"""Figures 4 and 5: the optimal trajectories of the benchmark instances."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from mibnb.benchmarks.obstacle_avoidance import X_LB, X_UB
from mibnb.benchmarks.soft_walls import D, LENGTH, U_UB
from mibnb.plots.style import BLUE, COLUMN, DARK, GRAY, GREEN, INK, ORANGE, RED, ZONE
from mibnb.problem import MIQP

SIZE = (COLUMN, 2.4)


def _legend(fig: plt.Figure, handles: list, labels: list[str]) -> None:
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), fontsize=7, handlelength=1.4,
               handletextpad=0.4, columnspacing=0.9)


def obstacle_avoidance(miqp: MIQP, solutions: list[np.ndarray]) -> plt.Figure:
    """Optimal positions among the obstacles, one path per instance."""
    L = miqp.meta["layout"]
    fig, ax = plt.subplots(figsize=SIZE)
    for j, (xmin, xmax, ymin, ymax) in enumerate(miqp.meta["obstacles"], 1):
        ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, facecolor=ZONE, edgecolor=GRAY, linewidth=0.8))
        ax.text((xmin + xmax) / 2, (ymin + ymax) / 2, f"obstacle\n{j}", ha="center", va="center", fontsize=6.5,
                color=DARK, linespacing=1.1)
    ax.scatter(*miqp.meta["goal"][:2], s=90, marker="*", color=RED, edgecolor=INK, linewidth=0.6, zorder=4)
    for z in solutions:
        p = np.array([z[L.x(i)[:2]] for i in range(L.N + 1)])
        ax.plot(*p.T, color=BLUE, linewidth=0.6, alpha=0.45)
        ax.scatter(*p[1:].T, s=2, color=BLUE, alpha=0.6, linewidth=0)
        ax.scatter(*p[0], s=12, marker="s", color=BLUE, alpha=0.8, linewidth=0)
    ax.set(xlim=(X_LB[0], X_UB[0]), ylim=(X_LB[1], X_UB[1]), aspect="equal", xticks=range(0, 11, 2),
           yticks=range(0, 11, 2), xlabel=r"Position $p^x$", ylabel=r"Position $p^y$")
    ax.grid(True)
    _legend(fig, [Rectangle((0, 0), 1, 1, facecolor=ZONE, edgecolor=GRAY), plt.Line2D([], [], color=BLUE),
                  plt.Line2D([], [], color=BLUE, marker="o", markersize=2, linestyle=""),
                  plt.Line2D([], [], color=BLUE, marker="s", markersize=3.5, linestyle=""),
                  plt.Line2D([], [], color=RED, marker="*", markersize=9, linestyle="", markeredgecolor=INK,
                             markeredgewidth=0.6)],
            ["Obstacle", "Trajectory", "Time step", "Start", "Goal"])
    return fig


def _pulses(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Step curve over stages 0..N with its zero runs blanked, so that only contact pulses show."""
    v = np.append(values, values[-1])
    t = np.repeat(np.arange(v.size), 2)[1:]
    y = np.repeat(v, 2)[:-1]
    zero = np.abs(y) < 1e-9
    flat = zero & np.r_[True, zero[:-1]] & np.r_[zero[1:], True]
    return t, np.where(flat, np.nan, y)


def soft_walls(miqp: MIQP, solutions: list[np.ndarray]) -> plt.Figure:
    """Optimal pole tip, force on the cart and contact forces, one line per instance."""
    L = miqp.meta["layout"]
    steps = np.arange(L.N + 1)
    wall = 1.4 * D
    fig, (tip, force, contact) = plt.subplots(3, 1, sharex=True, figsize=SIZE)

    for z in solutions:
        x = np.array([z[L.x(i)] for i in steps])
        u = np.array([z[L.u(i)[0]] for i in range(L.N)])
        chi = np.array([z[L.chi(i)] for i in range(L.N)])
        tip.plot(steps, x[:, 0] - LENGTH * x[:, 1], color=BLUE, linewidth=0.6, alpha=0.35)
        force.step(steps, np.r_[u, u[-1]], where="post", color=BLUE, linewidth=0.6, alpha=0.35)
        contact.plot(*_pulses(chi[:, 1]), color=ORANGE, linewidth=0.6, alpha=0.5)
        contact.plot(*_pulses(-chi[:, 0]), color=GREEN, linewidth=0.6, alpha=0.5)

    tip.axhspan(D, wall, color=ZONE, linewidth=0)
    tip.axhspan(-wall, -D, color=ZONE, linewidth=0)
    tip.text(0.3, (D + wall - 0.15) / 2, "Right wall", va="center", fontsize=7, color=DARK)
    tip.text(0.3, -(D + wall - 0.05) / 2, "Left wall", va="center", fontsize=7, color=DARK)
    tip.set_ylim(-wall, wall)
    for bound in (-U_UB, U_UB):
        force.axhline(bound, color=INK, linestyle=":", linewidth=0.9)
    contact.axhline(0, color=GRAY, linewidth=0.7)

    tip.set_ylabel("Pole tip\n" + r"$q - l\theta$", fontsize=8)
    force.set_ylabel("Force on cart\n" + r"$u$", fontsize=8)
    contact.set_ylabel("Contact\n" + r"$\chi_\mathrm{R}, -\chi_\mathrm{L}$", fontsize=8)
    contact.set(xlabel=r"Time step $i$", xlim=(0, L.N))
    fig.align_ylabels()
    for ax in (tip, force, contact):
        ax.grid(True)

    _legend(fig, [plt.Line2D([], [], color=BLUE), Rectangle((0, 0), 1, 1, color=ZONE),
                  plt.Line2D([], [], color=INK, linestyle=":", linewidth=0.9)], ["Trajectory", "Wall", "Force bound"])
    contact.legend([plt.Line2D([], [], color=ORANGE), plt.Line2D([], [], color=GREEN)], ["Right wall", "Left wall"],
                   loc="upper left", fontsize=7, handlelength=1.2, handletextpad=0.4, labelspacing=0.2,
                   borderaxespad=0.3)
    return fig
