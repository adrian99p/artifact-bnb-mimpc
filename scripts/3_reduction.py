"""Figure 3: the obstacle example (10), solved by five QP solvers as the node QP and as the reduced node QP (21)."""

import numpy as np
from scipy.sparse import csr_array

from mibnb.components.reduction import Reduction
from mibnb.plots.reduction import reduction_example
from mibnb.plots.style import save
from mibnb.problem import MIQP
from mibnb.qp.external import solve_relaxation

QP_SOLVERS = ["daqp", "clarabel", "highs", "piqp", "gurobi"]
M = 6.0     # The smallest big-M that leaves x free in [-5, 5]


def get_example_MIQP(target: float) -> MIQP:
    """min (x - target)^2 s.t. x <= -1 + M (1 - d1), x >= 1 - M (1 - d2), d1 + d2 = 1, -5 <= x <= 5, z = (x, d1, d2)."""
    return MIQP(
        P=csr_array(np.diag([2.0, 0.0, 0.0])), q=np.array([-2 * target, 0.0, 0.0]),
        A=csr_array(np.array([[0.0, 1.0, 1.0]])), b=np.array([1.0]),
        G=csr_array(np.array([[1.0, M, 0.0], [-1.0, 0.0, M]])), h=np.array([M - 1, M - 1]),
        lb=np.array([-5.0, 0.0, 0.0]), ub=np.array([5.0, 1.0, 1.0]),
        binary_idx=np.array([1, 2]), constant=target ** 2)


def sweep(targets: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """d1 returned by each QP solver at each target for the node QP, and fitted to its reduced QP (Algorithm 4)."""
    returned = {name: [] for name in QP_SOLVERS}
    reduced = {name: [] for name in QP_SOLVERS}
    for target in targets:
        miqp = get_example_MIQP(target)
        reduction = Reduction(miqp)
        miqp_reduced = reduction.reduced
        for name in QP_SOLVERS:
            returned[name].append(solve_relaxation(miqp, name)[1])
            reduced[name].append(reduction.fit(solve_relaxation(miqp_reduced, name))[1])
    return ({name: np.array(v) for name, v in returned.items()},
            {name: np.array(v) for name, v in reduced.items()})


def main():
    targets = np.linspace(-5.0, 5.0, 401)
    returned, reduced = sweep(targets)
    save(reduction_example(returned, reduced, targets), "3_reduction.pdf")


if __name__ == "__main__":
    main()
