"""Result of a branch-and-bound run."""

from dataclasses import dataclass, field

import numpy as np

from mibnb.problem import SolveStatus


@dataclass(slots=True)
class BnBResult:
    status: SolveStatus
    objective: float
    z: np.ndarray | None = field(repr=False)
    runtime: float
    nodes: int
    qp_solves: int
    qp_iterations: int
    qp_time: float
    propagation_time: float
    unfitted: int       # Reduced node QPs: groups without a fit
