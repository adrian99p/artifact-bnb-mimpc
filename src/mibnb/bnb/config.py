"""Configuration of a branch-and-bound run."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class BnBConfig:
    selection: Literal["BFS", "DFS", "DTB", "PLG"] = "BFS"
    branching: Literal["MF", "FF", "PC", "RE"] = "MF"
    qp: Literal["Gurobi", "GurobiR", "DQP", "DQPR"] = "Gurobi"
    propagation: Literal["none", "sparse", "condensed", "full"] = "none"
    completion: bool = False

    int_tol: float = 1e-6
    abs_gap: float = 1e-8
    time_limit: float = 60.0

    @property
    def name(self) -> str:
        name = f"{self.branching}-{self.selection}"
        if self.qp != "Gurobi":
            name += f"-{self.qp}"
        if self.propagation != "none":
            name += f"-P{self.propagation}"
        if self.completion:
            name += "-C"
        return name
