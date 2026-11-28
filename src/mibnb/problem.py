"""Mixed-Integer Quadratic Programming (MIQP) problem data and solver status."""

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from scipy.sparse import csr_array


@dataclass(frozen=True, slots=True)
class MIQP:
    """MIQP with binary variables.

    Minimize:
        0.5 * z.T @ P @ z + q.T @ z + constant

    Subject to:
        A @ z == b
        G @ z <= h
        lb <= z <= ub
        z[binary_idx] in {0, 1}
    """

    P: csr_array
    q: np.ndarray
    A: csr_array
    b: np.ndarray
    G: csr_array
    h: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    binary_idx: np.ndarray

    constant: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.q.size

    @property
    def n_binary(self) -> int:
        return self.binary_idx.size

    def objective(self, z: np.ndarray) -> float:
        return float(0.5 * z @ (self.P @ z) + self.q @ z + self.constant)


class SolveStatus(StrEnum):
    """Outcome of an MIQP or node QP solve."""

    OPTIMAL = "optimal"
    INFEASIBLE = "infeasible"
    CUTOFF = "cutoff"
    TIME_LIMIT = "time_limit"
    MAX_ITER = "max_iter"
    MAX_PROX_ITER = "max_prox_iter"
    FAILURE = "failure"
