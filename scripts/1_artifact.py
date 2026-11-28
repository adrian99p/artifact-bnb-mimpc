"""Figure 1: the obstacle example (10), solved by five QP solvers, before and after artifact completion."""

import numpy as np
from scipy.sparse import csr_array

from mibnb.components.completion import ArtifactCompletion
from mibnb.plots.artifact import artifact_example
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
    """d1 returned by each QP solver at each target, and after artifact completion."""
    returned = {name: [] for name in QP_SOLVERS}
    completed = {name: [] for name in QP_SOLVERS}
    for target in targets:
        miqp = get_example_MIQP(target)
        completion = ArtifactCompletion(miqp)
        for name in QP_SOLVERS:
            z = solve_relaxation(miqp, name)
            returned[name].append(z[1])
            completed[name].append(completion.complete(z, miqp.lb, miqp.ub)[1])
    return ({name: np.array(v) for name, v in returned.items()},
            {name: np.array(v) for name, v in completed.items()})


def main():
    targets = np.linspace(-5.0, 5.0, 401)
    returned, completed = sweep(targets)
    save(artifact_example(returned, completed, targets, M), "1_artifact.pdf")


if __name__ == "__main__":
    main()
