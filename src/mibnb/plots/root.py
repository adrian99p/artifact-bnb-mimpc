"""Figures 6 and 7: the root relaxation of one instance per benchmark, and the fractional binaries at the root."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from mibnb.benchmarks.soft_walls import D, LENGTH, contact_law
from mibnb.plots.style import COLUMN, DARK, GRAY, GREEN, LIGHT, LIGHT_BLUE, ORANGE, PAGE, PURPLE, RED, ZONE, title
from mibnb.problem import MIQP

# Classes of the binaries, and their colors
INTEGRAL, ARTIFACT, GENUINE, COST = range(4)
CLASS_COLORS = ["white", LIGHT_BLUE, ORANGE, "#bdbbb6"]
CLASS_LABELS = {ARTIFACT: "Artifact", GENUINE: "Genuine", COST: "With cost"}

STAGE_TITLES = ["Root QP", "+ Propagation", "+ Propagation + Completion"]
WIDTHS = [1.35, 1.0, 1.0, 1.0]      # Physical panel and the three heatmaps, the same in both rows
OPTIMAL = dict(color="black", lw=1.2, ls=(0, (4, 2)))
ROOTS = (GREEN, PURPLE)             # Root as returned, and after propagation
MARK = dict(ls="none", marker="s", mfc="none", mec=RED)
LAW_TOL = 1e-6                      # A contact force breaks the wall's law above this distance from it


def _classes(ax: plt.Axes, C: np.ndarray, labels: list[str], separators: list[float], name: str | None,
             counts: tuple[int, int], show_labels: bool) -> None:
    """Heatmap of the classes per binary (rows) and time step, with the counts as subtitle."""
    n_rows, N = C.shape
    ax.imshow(C, cmap=ListedColormap(CLASS_COLORS), norm=BoundaryNorm(np.arange(-0.5, 4.5), 4), aspect="auto",
              interpolation="nearest", extent=(-0.5, N - 0.5, n_rows - 0.5, -0.5))
    ax.set_xticks(np.arange(-0.5, N), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows), minor=True)
    ax.grid(which="minor", lw=0.5)
    ax.tick_params(which="minor", length=0)
    for y in separators:
        ax.axhline(y, color=GRAY, lw=1.0)
    ax.spines[:].set(visible=True, lw=0.8, color=GRAY)
    ax.set_yticks(range(n_rows), labels if show_labels else [])
    ax.tick_params(axis="y", length=3 if show_labels else 0)
    ax.set_xticks(range(0, N, 5))
    ax.set_xlabel(r"Time step $i$")
    if name:
        ax.set_title(name, fontsize=8.5, pad=13)
    ax.text(0.5, 1.02, f"{counts[0]} artifact, {counts[1]} genuine binaries", transform=ax.transAxes, ha="center",
            va="bottom", color=DARK)


def _heatmaps(sub, gs, res: dict, labels: list[str], separators: list[float], titles: bool) -> None:
    for k, (C, counts) in enumerate(res["panels"]):
        _classes(sub.add_subplot(gs[:, 1 + k]), C, labels, separators, STAGE_TITLES[k] if titles else None, counts,
                 show_labels=k == 0)


def _obstacle_avoidance(sub, miqp: MIQP, res: dict, labels: list[str], separators: list[float]) -> None:
    """Row (a): positions among the obstacles, those inside one marked, and the heatmaps."""
    L, obstacles, goal = miqp.meta["layout"], miqp.meta["obstacles"], miqp.meta["goal"]
    gs = sub.add_gridspec(1, 1 + len(res["panels"]), width_ratios=WIDTHS)
    ax = sub.add_subplot(gs[0])
    for k, (xmin, xmax, ymin, ymax) in enumerate(obstacles):
        ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, facecolor=ZONE, edgecolor=GRAY, lw=1.0,
                               zorder=1))
        ax.text((xmin + xmax) / 2, (ymin + ymax) / 2, f"{k + 1}", ha="center", va="center", fontsize=9, color=DARK)
    position = lambda z: np.array([z[L.x(i)[:2]] for i in range(L.N + 1)])
    ax.plot(*position(res["optimum"]).T, zorder=3, **OPTIMAL)
    for z, color in zip((res["root"], res["root_propagated"]), ROOTS):
        p = position(z)
        ax.plot(*p.T, color=color, lw=1.6, marker="o", ms=2.5, zorder=4)
        inside = np.array([[(xmin < q[0] < xmax) and (ymin < q[1] < ymax) for xmin, xmax, ymin, ymax in obstacles]
                           for q in p]).any(axis=1)
        ax.plot(*p[inside].T, ms=7, mew=1.3, zorder=5, **MARK)
    start = position(res["root"])[0]
    ax.plot(*goal[:2], marker="*", ms=11, color=RED, mec="black", mew=0.6, zorder=6)
    ax.plot(*start, marker="o", ms=5, mfc="white", mec="black", mew=1.0, zorder=6)
    ax.annotate("start", start, xytext=(-4, -4), textcoords="offset points", ha="right", va="top", color=DARK)
    ax.annotate("goal", goal[:2], xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", color=DARK)
    ax.set(xlim=(0, 10), ylim=(0, 10), xticks=range(0, 11, 2), yticks=range(0, 11, 2), xlabel=r"Position $p^x$",
           ylabel=r"Position $p^y$", aspect="equal")
    ax.grid(lw=0.6)
    _heatmaps(sub, gs, res, labels, separators, titles=True)


def _soft_walls(sub, miqp: MIQP, res: dict, labels: list[str], separators: list[float]) -> None:
    """Row (b): pole tip and contact forces, the steps whose force breaks the wall's law marked, and the heatmaps."""
    L = miqp.meta["layout"]
    gs = sub.add_gridspec(2, 1 + len(res["panels"]), width_ratios=WIDTHS)
    tip, contact = sub.add_subplot(gs[0, 0]), sub.add_subplot(gs[1, 0])
    t_state, t_input = np.arange(L.N + 1), np.arange(L.N)
    states = lambda z: np.array([z[L.x(i)] for i in range(L.N + 1)])
    forces = lambda z: np.array([z[L.chi(i)] for i in range(L.N)])     # chi_L, chi_R per step
    wall = 1.4 * D

    for y0, y1 in [(D, wall), (-wall, -D)]:
        tip.axhspan(y0, y1, color=ZONE, lw=0, zorder=0)
    tip.text(0.3, (D + wall) / 2, "Right wall", va="center", fontsize=7, color=DARK)
    tip.text(0.3, -(D + wall) / 2, "Left wall", va="center", fontsize=7, color=DARK)
    x_opt = states(res["optimum"])
    tip.plot(t_state, x_opt[:, 0] - LENGTH * x_opt[:, 1], **OPTIMAL)
    contact.axhline(0, color=GRAY, lw=0.6)
    for w in range(2):
        contact.step(t_input, forces(res["optimum"])[:, w] * [-1, 1][w], where="mid", **OPTIMAL)
    for z, color in zip((res["root"], res["root_propagated"]), ROOTS):
        x, chi = states(z), forces(z)
        broken = (np.abs(chi - contact_law(x[:-1])) > LAW_TOL).any(axis=1)
        tip_z = x[:, 0] - LENGTH * x[:, 1]
        tip.plot(t_state, tip_z, color=color, marker="o", ms=2)
        tip.plot(t_input[broken], tip_z[:-1][broken], ms=5.5, mew=1.1, **MARK)
        for w in range(2):     # -chi_L down, chi_R up
            contact.step(t_input, chi[:, w] * [-1, 1][w], where="mid", color=color)
    tip.set(xlim=(-0.5, L.N + 0.5), ylim=(-wall, wall), xticks=range(0, L.N + 1, 5), ylabel="Pole tip")
    tip.tick_params(labelbottom=False)
    contact.set(xlim=(-0.5, L.N + 0.5), xticks=range(0, L.N + 1, 5), ylabel=r"$\chi_R, -\chi_L$",
                xlabel=r"Time step $i$")
    sub.align_ylabels([tip, contact])
    _heatmaps(sub, gs, res, labels, separators, titles=False)


def root(oa: tuple, sw: tuple, solver: str) -> plt.Figure:
    """Figure 6, one row per benchmark; oa, sw: (miqp, result, row labels, separators)."""
    fig = plt.figure(figsize=(PAGE + 0.2, 4.6))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 0.8], hspace=0.04)
    _obstacle_avoidance(top, *oa)
    _soft_walls(bottom, *sw)
    top.suptitle("(a) Obstacle avoidance", x=0.01, ha="left", fontsize=9.5)
    bottom.suptitle("(b) Soft walls", x=0.01, ha="left", fontsize=9.5)

    handles = [Patch(facecolor=ZONE, edgecolor=GRAY, label="Obstacle, wall"),
               Line2D([], [], label="Optimal", **OPTIMAL),
               *[Line2D([], [], color=c, lw=1.6, marker="o", ms=2.5, label=f"Root ({solver}{extra})")
                 for c, extra in zip(ROOTS, ("", " + Propagation"))],
               Line2D([], [], ms=7, mew=1.3, label="Logic violated", **MARK),
               *[Patch(facecolor=CLASS_COLORS[c], edgecolor=LIGHT, label=label) for c, label in CLASS_LABELS.items()]]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, fontsize=8.5, handlelength=1.8,
               columnspacing=1.2)
    return fig


def statistics(panels: dict[str, list[dict]], solvers: dict[str, str], stages: list[str]) -> plt.Figure:
    """Figure 7: mean fractional binaries at the root by class, per solver and stage; one panel per benchmark."""
    stack = [("genuine", GENUINE), ("artifact", ARTIFACT), ("cost", COST)]
    fig, axes = plt.subplots(len(panels), 1, figsize=(COLUMN, 3.0))
    for k, (ax, (name, records)) in enumerate(zip(axes, panels.items())):
        x, ticks, top = 0.0, [], 0.0
        for solver, label in solvers.items():
            start = x
            for stage in stages:
                runs = [r for r in records if r["solver"] == solver and r["stage"] == stage]
                bottom = 0.0
                for key, c in stack:
                    height = np.mean([r[key] for r in runs])
                    ax.bar(x, height, bottom=bottom, width=0.8, color=CLASS_COLORS[c], edgecolor="white", lw=0.4)
                    bottom += height
                ax.text(x, bottom, f"{bottom:.0f}", ha="center", va="bottom", fontsize=6.5, color=DARK)
                top = max(top, bottom)
                ticks.append(x)
                x += 1
            ax.annotate(label, ((start + x - 1) / 2, 0), xycoords=("data", "axes fraction"), xytext=(0, -17),
                        textcoords="offset points", ha="center", va="top")
            x += 0.7
        ax.set_xticks(ticks, list(stages) * len(solvers), fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.set(xlim=(-0.7, x - 1), ylim=(0, 1.2 * top), ylabel="Fractional binaries")
        ax.grid(axis="y")
        title(ax, k, name)

    fig.legend(handles=[Patch(facecolor=CLASS_COLORS[c], edgecolor=LIGHT, label=CLASS_LABELS[c]) for _, c in stack],
               loc="outside upper center", ncols=3, handlelength=1.4, columnspacing=1.2)
    return fig
