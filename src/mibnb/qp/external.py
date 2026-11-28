"""QP relaxation of an MIQP, solved by an external solver through qpsolvers."""

import os
import sys
from contextlib import contextmanager, redirect_stdout

import numpy as np
import qpsolvers
from scipy.sparse import csc_matrix

from mibnb.problem import MIQP


def solve_relaxation(miqp: MIQP, solver: str) -> np.ndarray | None:
    """Solution of the QP relaxation (binaries in [0, 1]), or None if the solver finds none."""
    mat = (lambda M: M.toarray()) if solver in qpsolvers.dense_solvers else csc_matrix
    problem = qpsolvers.Problem(mat(miqp.P), miqp.q, mat(miqp.G), miqp.h, mat(miqp.A), miqp.b, miqp.lb, miqp.ub)
    with _silent_stdout():
        solution = qpsolvers.solve_problem(problem, solver=solver)
    return solution.x if solution.found else None


@contextmanager
def _silent_stdout():
    sys.stdout.flush()
    saved = os.dup(1)
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        os.dup2(devnull.fileno(), 1)
        try:
            yield
        finally:
            os.dup2(saved, 1)
            os.close(saved)
