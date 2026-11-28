"""Branch-and-bound node."""

from dataclasses import dataclass
from math import inf

import numpy as np

from mibnb.problem import SolveStatus

FREE = -1.0     # Entry of a node's fixings (one per binary: FREE, 0 or 1) for a binary that is not fixed


@dataclass(slots=True, eq=False)
class Node:
    fixed: np.ndarray
    bound: float = -inf                     # The parent's objective
    warm_start: object | None = None        # The parent's, for the node QP solver
    lb: np.ndarray | None = None            # Bounds of the parent after propagation
    ub: np.ndarray | None = None
    propagation_complete: bool = False
    branch_var: int = -1                    # Binary fixed last, -1 at the root
    branch_dist: float = 0.0                # Its distance in the parent's solution to the value fixed
    relaxation: tuple[SolveStatus, float, np.ndarray] | None = None     # Solved ahead by strong branching

    @property
    def is_solved(self) -> bool:
        return self.relaxation is not None

    @classmethod
    def root(cls, n_binary: int, lb: np.ndarray, ub: np.ndarray) -> "Node":
        return cls(np.full(n_binary, FREE), lb=lb, ub=ub)

    def child(self, j: int, value: float, bound: float, warm_start: object | None, dist: float = 0.0) -> "Node":
        """Child with binary j fixed to value."""
        fixed = self.fixed.copy()
        fixed[j] = value
        return Node(
            fixed=fixed, bound=bound, warm_start=warm_start,
            lb=self.lb, ub=self.ub, propagation_complete=self.propagation_complete,
            branch_var=j, branch_dist=dist,
        )
