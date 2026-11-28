"""Figure 3: the obstacle example solved as the node QP and as the reduced node QP."""

import matplotlib.pyplot as plt
import numpy as np

from mibnb.plots.artifact import _solvers
from mibnb.plots.style import COLUMN


def reduction_example(returned: dict[str, np.ndarray], reduced: dict[str, np.ndarray],
                      targets: np.ndarray) -> plt.Figure:
    """d1 of each QP solver against the target, (a) for the node QP and (b) fitted to the reduced QP."""
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(COLUMN, 2.3))
    _solvers(left, returned, targets, "(a) Node QP")
    left.set_ylabel(r"$\delta_1$")
    _solvers(right, reduced, targets, "(b) Reduced node QP")
    for ax in (left, right):
        ax.set_xticks([-5, -1, 1, 5])
    fig.legend(handles=left.get_legend_handles_labels()[0], loc="outside upper center", ncols=3, handlelength=1.8,
               columnspacing=1.0)
    return fig
