"""Figures 8 to 11: B&B node counts and runtimes."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.ticker import LogLocator, MaxNLocator

from mibnb.experiments import gmean_ratio
from mibnb.plots.style import BLUE, COLUMN, DARK, GRAY, GREEN, ORANGE, PAGE, PURPLE, RED, box, log_axis, title

VARIANT_COLORS = (DARK, BLUE, PURPLE, GREEN, RED, ORANGE)    # Ablation variants, in the order given
RULES = {"MF": "Most fractional", "FF": "First fractional", "PC": "Pseudocost", "RE": "Reliability"}
GRID_COLORS, GRID_FILLS = (DARK, GREEN, ORANGE), (0.0, 0.45, 0.45)     # Without (hollow), P+C, P+R


def _ms(runs: list[dict]) -> np.ndarray:
    return 1e3 * np.array([r["runtime"] for r in runs])


def _above(ax: plt.Axes, x: float, text: str, **kwargs) -> None:
    """A small text above the axes at x."""
    ax.annotate(text, (x, 1), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points",
                ha="center", va="bottom", **kwargs)


def ablation(panels: dict[str, dict[str, list[dict]]]) -> plt.Figure:
    """Figure 8: nodes per instance of each variant (panels: title -> label -> runs), with the geometric-mean
    reduction of nodes and runtime over the first variant above it; one panel per benchmark."""
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(panels), 1, figsize=(COLUMN, 1.45 * len(panels)), squeeze=False)
    for k, (ax, (name, variants)) in enumerate(zip(axes[:, 0], panels.items())):
        reference = next(iter(variants.values()))
        nodes = np.array([r["nodes"] for runs in variants.values() for r in runs])
        for x, ((label, runs), color) in enumerate(zip(variants.items(), VARIANT_COLORS)):
            n = np.array([r["nodes"] for r in runs])
            ax.scatter(x + rng.uniform(-0.15, 0.15, n.size), n, s=3, color=color, alpha=0.3, linewidth=0)
            box(ax, x, n, color)
            unsolved = sum(not r["correct"] for r in runs)
            text = ("reference" if x == 0 else rf"{gmean_ratio(runs, reference, 'nodes'):.1f}$\times$ nodes"
                    "\n" rf"{gmean_ratio(runs, reference):.1f}$\times$ time")
            _above(ax, x, text + (f"\n({unsolved} unsolved)" if unsolved else ""), fontsize=6, linespacing=1.1)
        log_axis(ax.yaxis)
        ax.set_ylim(max(0.7, 0.6 * nodes.min()), 1.6 * nodes.max())
        ax.set_xticks(range(len(variants)), list(variants))
        ax.tick_params(axis="x", length=0)
        ax.set(xlim=(-0.6, len(variants) - 0.4), ylabel="Nodes")
        ax.grid(True, axis="y")
        title(ax, k, name, pad=24)
    return fig


def grid(panels: dict[str, dict[str, list[dict]]], variants: dict[tuple[str, str], tuple[str, ...]],
         references: dict[str, tuple[str, str]],
         labels: tuple[str, ...] = ("Without", "Propagation + completion", "Propagation + reduction")) -> plt.Figure:
    """Figure 9: runtimes of each branching rule and node selection (variants: (rule, selection) -> solver names),
    one box per variant, with the reference solvers on the left (references: tick label -> (solver, color)) and the
    geometric-mean speedup of the last variant over the first reference above; panels: title -> runs by solver."""
    n = len(labels)
    width = 0.84 / n
    offsets = (np.arange(n) - (n - 1) / 2) * width
    fig, axes = plt.subplots(len(panels), 1, figsize=(PAGE, 1.9 * len(panels)), squeeze=False)
    for k, (ax, (name, runs)) in enumerate(zip(axes[:, 0], panels.items())):
        first = next(iter(references.values()))[0]
        ax.axhline(np.median(_ms(runs[first])), color=BLUE, linestyle=":", linewidth=1.0)
        spacing = 1.25      # Between the references, so that their two-line tick labels do not touch
        for j, (solver, color) in enumerate(references.values()):
            box(ax, spacing * j, _ms(runs[solver]), color, fill=0.45, width=0.86 * width)
            if j:
                s = gmean_ratio(runs[solver], runs[first])
                unsolved = sum(not r["correct"] for r in runs[solver])
                text = rf"{s:.{0 if s >= 10 else 1}f}" if s >= 1 else rf"1/{1 / s:.0f}"
                _above(ax, spacing * j, text + r"$\times$" + (f"\n({unsolved})" if unsolved else ""), fontsize=6)
        ticks, ticklabels = [spacing * j for j in range(len(references))], list(references)
        x = spacing * (len(references) - 1) + 1.5

        # One group per branching rule, one set of boxes per node selection
        for rule in dict.fromkeys(rule for rule, _ in variants):
            ax.axvline(x - 0.75, color=GRAY, linewidth=0.5, alpha=0.4)
            start = x
            for (variant_rule, selection), names in variants.items():
                if variant_rule != rule:
                    continue
                for offset, solver, color, fill in zip(offsets, names, GRID_COLORS, GRID_FILLS):
                    box(ax, x + offset, _ms(runs[solver]), color, fill=fill, width=0.86 * width)
                s = gmean_ratio(runs[names[-1]], runs[first])
                unsolved = sum(not r["correct"] for solver in names for r in runs[solver])
                _above(ax, x, rf"{s:.{0 if s >= 10 else 1}f}$\times$" + (f"\n({unsolved})" if unsolved else ""),
                       fontsize=6)
                ticks.append(x)
                ticklabels.append(selection)
                x += 1
            ax.annotate(f"{RULES[rule]} ({rule})", ((start + x - 1) / 2, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -13), textcoords="offset points", ha="center", va="top", fontsize=7)
            x += 0.5

        log_axis(ax.yaxis)
        ax.set_xticks(ticks, ticklabels, fontsize=6.5)
        ax.tick_params(axis="x", length=0, labelcolor=DARK)
        ax.set(xlim=(-0.6, x - 0.9), ylabel="Runtime [ms]")
        ax.grid(True, axis="y")
        title(ax, k, name, pad=11)

    fig.legend([*[plt.Rectangle((0, 0), 1, 1, facecolor=to_rgba(color, fill), edgecolor=color)
                  for color, fill in zip(GRID_COLORS[:n], GRID_FILLS)],
                plt.Line2D([], [], color=BLUE, linestyle=":", linewidth=1.0), plt.Line2D([], [], linestyle="")],
               [*labels, f"{next(iter(references)).replace(chr(10), ' ')} median",
                rf"$a\times$: speedup over {next(iter(references)).replace(chr(10), ' ')}"],
               loc="outside upper center", ncols=n + 2, handlelength=1.4, columnspacing=1.2, fontsize=7)
    return fig


def horizon(panels: dict[str, dict[int, dict[str, list[dict]]]], series: dict[str, tuple[str, str]]) -> plt.Figure:
    """Figure 10: median runtime over the instances against the horizon, with the interquartile range as a band,
    per series (label -> (color, marker)); panels: title -> horizon -> label -> runs."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(COLUMN, 1.45 * len(panels)), squeeze=False)
    for k, (ax, (name, by_horizon)) in enumerate(zip(axes[:, 0], panels.items())):
        horizons = sorted(by_horizon)
        for label, (color, marker) in series.items():
            runs = [by_horizon[N][label] for N in horizons]
            q = np.array([np.percentile(_ms(r), [25, 50, 75]) for r in runs])
            ax.fill_between(horizons, q[:, 0], q[:, 2], color=color, alpha=0.15, linewidth=0)
            ax.plot(horizons, q[:, 1], color=color, marker=marker, markersize=3.5, linewidth=1.3, label=label)
            for N, median, r in zip(horizons, q[:, 1], runs):
                if unsolved := sum(not x["correct"] for x in r):
                    ax.annotate(f"({unsolved})", (N, median), xytext=(0, 4), textcoords="offset points",
                                ha="center", fontsize=6, color=color)
        log_axis(ax.yaxis)
        ax.yaxis.set_major_locator(LogLocator(numticks=10))     # Every decade, also on a short panel
        ax.set_xticks(horizons)
        ax.set_ylabel("Runtime [ms]")
        ax.grid(True)
        title(ax, k, name)
    axes[-1, 0].set_xlabel(r"Horizon $N$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=len(series),
               handlelength=1.2, handletextpad=0.4, columnspacing=0.8, fontsize=7)
    return fig


def closed_loop(panels: dict[str, tuple[dict[str, list[dict]], float]],
                series: dict[str, tuple[str, str]]) -> plt.Figure:
    """Figure 11, one row per benchmark (panels: title -> (label -> runs, sampling period [ms])): left, the
    distribution of the solve time over all sampling instants; right, the median over the runs per time step."""
    fig, axes = plt.subplots(len(panels), 2, figsize=(PAGE, 1.2 * len(panels) + 0.3), squeeze=False,
                             width_ratios=[1.0, 1.6])
    for k, ((cdf, per_step), (name, (by_label, period))) in enumerate(zip(axes, panels.items())):
        steps = sorted({r["step"] for runs in by_label.values() for r in runs})
        for label, (color, marker) in series.items():
            runs = by_label[label]

            # Distribution over all sampling instants
            t = np.sort(_ms(runs))
            cdf.step(t, np.arange(1, t.size + 1) / t.size, where="post", color=color, linewidth=1.3, label=label)

            # Per time step: median over the runs
            per_step.plot(steps, [np.median(_ms([r for r in runs if r["step"] == s])) for s in steps], color=color,
                          marker=marker, markersize=2.5, linewidth=1.2)

        log_axis(cdf.xaxis)
        cdf.set(ylim=(-0.03, 1.08), yticks=[0, 0.5, 1.0], ylabel="Share of samples")
        log_axis(per_step.yaxis)
        per_step.set(xlim=(steps[0] - 0.5, steps[-1] + 0.5), ylabel="Solve time [ms]")
        per_step.xaxis.set_major_locator(MaxNLocator(integer=True))
        for j, ax in enumerate((cdf, per_step)):
            ax.grid(True)
            title(ax, 2 * k + j, name)
    axes[-1, 0].set_xlabel("Solve time per sample [ms]")
    axes[-1, 1].set_xlabel(r"Closed-loop time step $k$")

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=len(series) + 1,
               handlelength=1.6, columnspacing=1.2)
    return fig
