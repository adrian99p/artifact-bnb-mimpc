"""BnB-DAQP (Arnstrom and Axehill, 2023) on the condensed MIQP, the second reference solver of Section 7.1."""

from dataclasses import dataclass
from math import inf
from time import perf_counter

import daqp
import numpy as np

from mibnb.problem import MIQP, SolveStatus

EPS = 1e-2          # Regularization EPS (d^2 - d) / 2 of the cost-free binaries, zero at 0 and 1 (exact)
EPS_FREE = 1e-6     # Ridge on the cost-free continuous variables, the contact forces of soft walls
BINARY, EQUALITY = 16, 5        # DAQP constraint senses
OPTIMAL, INFEASIBLE = 1, -1     # DAQP exit flags


@dataclass(frozen=True, slots=True)
class BnBDAQPResult:
    status: SolveStatus
    objective: float
    z: np.ndarray | None
    runtime: float
    nodes: int


def condense(miqp: MIQP) -> tuple[np.ndarray, ...]:
    """DAQP data (H, f, A, bu, bl, sense) of the MIQP with the states eliminated, and (T, t) with z = T y + t."""
    L = miqp.meta["layout"]
    n = miqp.n
    A, G, P = miqp.A.toarray(), miqp.G.toarray(), miqp.P.toarray()
    fixed = np.flatnonzero(miqp.lb == miqp.ub)
    states = np.concatenate([L.x(i) for i in range(1, L.N + 1)])
    free = np.setdiff1d(np.arange(n), np.r_[fixed, states])
    dynamics = np.flatnonzero(np.abs(A[:, states]).sum(axis=1) > 0)
    rest = np.setdiff1d(np.arange(A.shape[0]), dynamics)
    S = A[np.ix_(dynamics, states)]

    # z = T y + t
    T = np.zeros((n, free.size))
    t = np.zeros(n)
    T[free, np.arange(free.size)] = 1.0
    t[fixed] = miqp.lb[fixed]
    T[states] = -np.linalg.solve(S, A[np.ix_(dynamics, free)])
    t[states] = np.linalg.solve(S, miqp.b[dynamics] - A[np.ix_(dynamics, fixed)] @ t[fixed])

    # Cost, positive definite
    H = T.T @ P @ T
    f = T.T @ (P @ t + miqp.q)
    binary = np.searchsorted(free, miqp.binary_idx)
    H[binary, binary] += EPS
    f[binary] -= EPS / 2
    cost_free = np.flatnonzero((np.diag(P)[free] == 0) & ~np.isin(free, miqp.binary_idx))
    H[cost_free, cost_free] += EPS_FREE
    H = 0.5 * (H + H.T)

    # Rows: the other equalities, the inequalities and the state bounds, those without variables left out, unit norm
    Ae, be = A[rest] @ T, miqp.b[rest] - A[rest] @ t
    Gi, hi = G @ T, miqp.h - G @ t
    Xs, xl, xu = T[states], miqp.lb[states] - t[states], miqp.ub[states] - t[states]
    keep_e, keep_i, keep_x = (np.abs(M).sum(axis=1) > 1e-12 for M in (Ae, Gi, Xs))
    rows = np.vstack([Ae[keep_e], Gi[keep_i], Xs[keep_x]])
    scale = 1.0 / np.linalg.norm(rows, axis=1)
    rows *= scale[:, None]
    bu = np.r_[miqp.ub[free], scale * np.r_[be[keep_e], hi[keep_i], xu[keep_x]]]
    bl = np.r_[miqp.lb[free], scale * np.r_[be[keep_e], np.full(keep_i.sum(), -1e30), xl[keep_x]]]
    sense = np.zeros(bu.size, dtype=np.int32)
    sense[binary] = BINARY
    sense[free.size:free.size + keep_e.sum()] = EQUALITY
    return np.ascontiguousarray(H), f, np.ascontiguousarray(rows), bu, bl, sense, T, t


def solve_with_bnbdaqp(miqp: MIQP, time_limit: float = inf) -> BnBDAQPResult:
    """BnB-DAQP with its defaults, timing daqp.solve only; the objective at z with the binaries rounded."""
    H, f, A, bu, bl, sense, T, t = condense(miqp)
    start = perf_counter()
    y, _, exitflag, info = daqp.solve(H, f, A, bu, bl, sense, time_limit=0.0 if time_limit == inf else time_limit)
    runtime = perf_counter() - start
    if exitflag != OPTIMAL:
        status = SolveStatus.INFEASIBLE if exitflag == INFEASIBLE else SolveStatus.FAILURE
        return BnBDAQPResult(status, inf, None, runtime, int(info["nodes"]))
    z = T @ y + t
    z[miqp.binary_idx] = np.round(z[miqp.binary_idx])
    return BnBDAQPResult(SolveStatus.OPTIMAL, miqp.objective(z), z, runtime, int(info["nodes"]))
