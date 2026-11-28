"""Branching rules (Section 2.4; Achterberg, 2007, Ch. 5)."""

from abc import ABC, abstractmethod
from math import inf

import numpy as np
from numba import njit

from mibnb.bnb.config import BnBConfig
from mibnb.bnb.node import Node
from mibnb.problem import MIQP

SCORE_EPS = 1e-6        # Epsilon of the product score
RELIABILITY = 3         # Observations after which a pseudocost is reliable
LOOKAHEAD = 4           # Strong branching stops when the best score is unchanged for this many candidates


@njit(cache=True)
def fractionality(z, binary_idx, x, frac):
    """x = z[binary_idx] and frac = |x - round(x)| in place; returns the largest frac."""
    best = -1.0
    for p in range(binary_idx.size):
        v = z[binary_idx[p]]
        f = abs(v - np.rint(v))
        x[p] = v
        frac[p] = f
        if f > best:
            best = f
    return best


class Branching(ABC):
    search = None       # The solver, set by it; strong branching uses its probe() and prune_at

    def __init__(self, miqp: MIQP, config: BnBConfig):
        self.int_tol = config.int_tol

    @abstractmethod
    def select(self, x: np.ndarray, frac: np.ndarray) -> int:
        """Position of the binary to branch on."""

    def children(self, node: Node, k: int, xk: float, objective: float, warm_start: object | None) -> list[Node]:
        """The down and the up child of binary k, with the parent's objective and warm start."""
        down = node.child(k, 0.0, objective, warm_start, xk)
        up = node.child(k, 1.0, objective, warm_start, 1.0 - xk)
        return [down, up]

    def branch(self, node: Node, objective: float, warm_start: object | None,
               x: np.ndarray, frac: np.ndarray) -> list[Node]:
        k = self.select(x, frac)
        return self.children(node, k, x[k], objective, warm_start)

    def update(self, node: Node, objective: float) -> None:
        """Observe the objective of a solved node, for the rules that learn."""


class MostFractional(Branching):
    """Binary closest to 0.5."""

    def select(self, x: np.ndarray, frac: np.ndarray) -> int:
        return int(frac.argmax())


class FirstFractional(Branching):
    """Most fractional binary in the earliest stage with a fractional binary."""

    def __init__(self, miqp: MIQP, config: BnBConfig):
        super().__init__(miqp, config)
        self.stage_size = miqp.meta["layout"].nd

    def select(self, x: np.ndarray, frac: np.ndarray) -> int:
        k = int(np.argmax(frac > self.int_tol))
        start = (k // self.stage_size) * self.stage_size
        return start + int(frac[start:start + self.stage_size].argmax())


def score(down: float, up: float) -> float:
    """Product score of the objective gains of the two children."""
    return max(down, SCORE_EPS) * max(up, SCORE_EPS)


@njit(cache=True)
def _scores(x, candidates, psi, eta, mean):
    """Product scores of the candidates' pseudocost estimates; an unobserved pseudocost is its direction's mean."""
    scores = np.empty(candidates.size)
    for i in range(candidates.size):
        k = candidates[i]
        down = psi[0, k] if eta[0, k] > 0 else mean[0]
        up = psi[1, k] if eta[1, k] > 0 else mean[1]
        scores[i] = max(x[k] * down, SCORE_EPS) * max((1.0 - x[k]) * up, SCORE_EPS)
    return scores


class Pseudocost(Branching):
    """Pseudocost branching; negative gains count as 0."""

    def __init__(self, miqp: MIQP, config: BnBConfig):
        super().__init__(miqp, config)
        self.sigma = np.zeros((2, miqp.n_binary))                   # Sums of the unit gains, down and up
        self.eta = np.zeros((2, miqp.n_binary), dtype=np.int64)     # Numbers of observations
        self.psi = np.zeros((2, miqp.n_binary))                     # Pseudocosts, where eta > 0
        self.mean = np.ones(2)                                      # Mean of the observed pseudocosts, 1 if none
        self.stale = False                                          # Observed since the means were computed

    def observe(self, k: int, d: int, gain: float, dist: float) -> None:
        """A child's objective gain in direction d of binary k, at distance dist from the parent's value."""
        self.sigma[d, k] += max(gain, 0.0) / dist
        self.eta[d, k] += 1
        self.psi[d, k] = self.sigma[d, k] / self.eta[d, k]
        self.stale = True

    def update(self, node: Node, objective: float) -> None:
        """The root and nodes solved ahead are skipped: strong branching observed the latter."""
        if node.branch_var >= 0 and not node.is_solved:
            k = node.branch_var
            self.observe(k, int(node.fixed[k]), objective - node.bound, node.branch_dist)

    def scores(self, x: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        if self.stale:                                              # The means only when scored
            for d in (0, 1):
                observed = self.psi[d, self.eta[d] > 0]
                if observed.size:
                    self.mean[d] = observed.sum() / observed.size
            self.stale = False
        return _scores(x, candidates, self.psi, self.eta, self.mean)

    def select(self, x: np.ndarray, frac: np.ndarray) -> int:
        candidates = np.flatnonzero(frac > self.int_tol)
        return int(candidates[self.scores(x, candidates).argmax()])


class Reliability(Pseudocost):
    """Reliability branching: strong branching on the candidates with unreliable pseudocosts."""

    def __init__(self, miqp: MIQP, config: BnBConfig):
        super().__init__(miqp, config)
        self.binary_idx = miqp.binary_idx

    def branch(self, node: Node, objective: float, warm_start: object | None,
               x: np.ndarray, frac: np.ndarray) -> list[Node]:
        """A pruned child fixes the binary, and the node continues as the other child."""
        children = self.choose(node, objective, warm_start, x, frac)
        while len(children) == 1 and children[0].is_solved:
            node = children[0]
            _, objective, z = node.relaxation
            if objective >= self.search.prune_at:
                return []
            x = z[self.binary_idx]
            frac = np.abs(x - np.round(x))
            if frac.max() <= self.int_tol:      # Integral, but kept by the tolerances: the search accepts it
                return [node]
            children = self.choose(node, objective, node.warm_start, x, frac)
        return children

    def strong(self, node: Node, k: int, xk: float, objective: float,
               warm_start: object | None) -> tuple[list[Node], float]:
        """Probe both children of binary k: the children kept and their score; the gains update the pseudocosts."""
        gain = [0.0, 0.0]
        kept = []
        for child in self.children(node, k, xk, objective, warm_start):
            child_objective = self.search.probe(child)
            if child_objective < inf:
                d = int(child.fixed[k])
                gain[d] = child_objective - objective
                self.observe(k, d, gain[d], child.branch_dist)
                kept.append(child)
        return kept, score(*gain)

    def choose(self, node: Node, objective: float, warm_start: object | None, x: np.ndarray,
               frac: np.ndarray) -> list[Node]:
        """The children of the best-scoring candidate, or the children kept once a candidate's child is pruned."""
        candidates = np.flatnonzero(frac > self.int_tol)
        scores = self.scores(x, candidates)
        unreliable = self.eta[:, candidates].min(axis=0) < RELIABILITY
        kept: dict[int, list[Node]] = {}            # Strong-branched candidates and their children

        # Strong branching on the unreliable candidates, best first, until the best score is unchanged for LOOKAHEAD
        unchanged = 0
        for i in np.argsort(-scores, kind="stable"):
            if not unreliable[i]:
                continue
            if unchanged == LOOKAHEAD:
                break
            best = scores.max()
            k = int(candidates[i])
            children, scores[i] = self.strong(node, k, x[k], objective, warm_start)
            if len(children) < 2:
                return children
            kept[i] = children
            unchanged = unchanged + 1 if scores.max() == best else 0

        i = int(scores.argmax())
        k = int(candidates[i])
        return kept[i] if i in kept else self.children(node, k, x[k], objective, warm_start)


BRANCHING: dict[str, type[Branching]] = {
    "MF": MostFractional,
    "FF": FirstFractional,
    "PC": Pseudocost,
    "RE": Reliability,
}
