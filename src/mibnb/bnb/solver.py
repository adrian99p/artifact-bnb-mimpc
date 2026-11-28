"""Branch-and-bound (Algorithm 5) for the MIQPs of mixed-integer MPC."""

from math import inf
from time import perf_counter

import numpy as np

from mibnb.bnb.branching import BRANCHING, fractionality
from mibnb.bnb.config import BnBConfig
from mibnb.bnb.node import FREE, Node
from mibnb.bnb.relaxation import QP_BACKEND
from mibnb.bnb.result import BnBResult
from mibnb.bnb.selection import SELECTION
from mibnb.components.completion import ArtifactCompletion
from mibnb.components.propagation import BoundPropagation
from mibnb.problem import MIQP, SolveStatus


class BnBSolver:
    def __init__(self, miqp: MIQP, config: BnBConfig = BnBConfig()):
        self.miqp = miqp
        self.config = config

        # Components
        self.qp = QP_BACKEND[config.qp](miqp)
        self.branching = BRANCHING[config.branching](miqp, config)
        self.queue = SELECTION[config.selection]()
        self.branching.search = self
        self.propagation = None if config.propagation == "none" else BoundPropagation(miqp, config.propagation)
        self.completion = ArtifactCompletion(miqp, config.int_tol) if config.completion else None

        # Incumbent
        self.incumbent = self.prune_at = inf
        self.incumbent_z: np.ndarray | None = None

        # Statistics
        self.nodes = 0
        self.start = self.deadline = 0.0
        self.propagation_time = 0.0

    def solve(self) -> BnBResult:
        self.start = perf_counter()
        self.deadline = self.start + self.config.time_limit
        queue, branching, qp = self.queue, self.branching, self.qp
        binary_idx, int_tol = self.miqp.binary_idx, self.config.int_tol
        x, frac = np.empty(binary_idx.size), np.empty(binary_idx.size)

        queue.push([Node.root(self.miqp.n_binary, self.miqp.lb, self.miqp.ub)])

        while (status := self._termination()) is None:

            # Select node
            node = queue.pop()
            if node.bound >= self.prune_at:
                continue
            self.nodes += 1

            # Propagate, unless done ahead by strong branching
            if not node.is_solved and not self._propagate(node):
                continue

            # Solve the node QP, unless done ahead by strong branching
            qp_status, objective, z = node.relaxation if node.is_solved else qp.solve(node)

            # Prune
            if qp_status in (SolveStatus.INFEASIBLE, SolveStatus.CUTOFF):
                continue
            if qp_status is not SolveStatus.OPTIMAL:
                queue.push([node])
                return self._result(qp_status)
            branching.update(node, objective)
            if objective >= self.prune_at:
                continue

            # Complete the cost-free binaries, unless done ahead by strong branching
            if not node.is_solved:
                z = self._complete(node, z)

            # Integral: new incumbent
            if fractionality(z, binary_idx, x, frac) <= int_tol:
                self._update_incumbent(objective, z)
                continue

            # Branch: a node solved ahead has its own warm start, otherwise the QP solver holds it
            warm_start = node.warm_start if node.is_solved else qp.get_warm_start()
            queue.push(branching.branch(node, objective, warm_start, x, frac))

        return self._result(status)

    def _termination(self) -> SolveStatus | None:
        if self.queue.lower_bound() >= self.prune_at:
            return SolveStatus.OPTIMAL if self.incumbent_z is not None else SolveStatus.INFEASIBLE
        if perf_counter() >= self.deadline:
            return SolveStatus.TIME_LIMIT
        return None

    def probe(self, child: Node) -> float:
        """Strong branching: solve the child ahead and keep its relaxation on it; its objective, or inf if pruned."""
        if not self._propagate(child):
            return inf
        status, objective, z = self.qp.solve(child)
        if status in (SolveStatus.INFEASIBLE, SolveStatus.CUTOFF):
            return inf
        if status is not SolveStatus.OPTIMAL:
            return child.bound                  # Solved again when selected
        z = self._complete(child, z)
        child.relaxation, child.warm_start, child.bound = (status, objective, z), self.qp.get_warm_start(), objective

        # An integral child becomes the incumbent and is pruned with the others that cannot beat it
        if objective < self.prune_at:
            x = z[self.miqp.binary_idx]
            if np.abs(x - np.round(x)).max() <= self.config.int_tol:
                self._update_incumbent(objective, z)
        return objective if objective < self.prune_at else inf

    def _propagate(self, node: Node) -> bool:
        """Give the node its own bounds with its fixings, tightened by propagation; False if infeasible."""
        if self.propagation is None and self.completion is None:
            return True
        start = perf_counter()
        node.lb, node.ub = node.lb.copy(), node.ub.copy()
        if self.propagation is None:            # Completion needs the bounds of the fixings
            binary_idx, fixed = self.miqp.binary_idx, node.fixed != FREE
            node.lb[binary_idx[fixed]] = node.ub[binary_idx[fixed]] = node.fixed[fixed]
            return True
        feasible, node.propagation_complete = self.propagation.propagate_node(
            node.fixed, node.lb, node.ub, not node.propagation_complete)
        self.propagation_time += perf_counter() - start
        return feasible

    def _complete(self, node: Node, z: np.ndarray) -> np.ndarray:
        """Artifact completion of z within the node's bounds, if enabled."""
        return z if self.completion is None else self.completion.complete(z, node.lb, node.ub)

    def _update_incumbent(self, objective: float, z: np.ndarray) -> None:
        self.incumbent, self.incumbent_z = objective, z
        self.prune_at = objective - self.config.abs_gap
        self.qp.set_cutoff(self.prune_at)
        self.queue.set_incumbent(self.prune_at)

    def _result(self, status: SolveStatus) -> BnBResult:
        return BnBResult(
            status=status, objective=self.incumbent, z=self.incumbent_z, runtime=perf_counter() - self.start,
            nodes=self.nodes, qp_solves=self.qp.n_solves, qp_iterations=self.qp.n_iterations,
            qp_time=self.qp.time, propagation_time=self.propagation_time, unfitted=self.qp.unfitted,
        )


def solve_with_bnb(miqp: MIQP, config: BnBConfig = BnBConfig()) -> BnBResult:
    return BnBSolver(miqp, config).solve()
