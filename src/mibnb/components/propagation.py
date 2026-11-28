"""Bound propagation (Algorithm 3) on the sparse rows, the condensed rows, or both (full), Section 3.3."""

import numpy as np
from numba import njit
from scipy.sparse import csr_array

from mibnb.bnb.node import FREE
from mibnb.problem import MIQP

MIN_STEP = 1e-3     # Smallest relative tightening of a continuous bound
FEAS_TOL = 1e-6     # Relative violation that proves infeasibility
INT_TOL = 1e-6      # Tolerance when rounding the bounds of binaries
WORK = 10           # Work limit, in passes over all coefficients


def dynamics(miqp: MIQP) -> tuple[int, np.ndarray]:
    """Number of dynamics rows (the first rows of A) and indices of the future states."""
    if "n_dyn" in miqp.meta:
        return miqp.meta["n_dyn"], miqp.meta["future_states"]
    L = miqp.meta["layout"]
    return L.nx * L.N, np.concatenate([L.x(i) for i in range(1, L.N + 1)])


def condensed_rows(miqp: MIQP) -> tuple[np.ndarray, np.ndarray]:
    """Rows of G, the other equalities and the state bounds, with z[X] = S @ z[R] + s substituted (13)."""
    n_dyn, X = dynamics(miqp)
    R = np.setdiff1d(np.arange(miqp.n), X)
    D = miqp.A[:n_dyn].toarray()
    solution = np.linalg.solve(D[:, X], np.column_stack([-D[:, R], miqp.b[:n_dyn]]))
    S, s = solution[:, :-1], solution[:, -1]

    A, b = miqp.A[n_dyn:].toarray(), miqp.b[n_dyn:]
    E = np.zeros((X.size, miqp.n))
    E[np.arange(X.size), X] = 1.0
    C = np.vstack([miqp.G.toarray(), A, -A, E, -E])
    d = np.concatenate([miqp.h, b, -b, miqp.ub[X], -miqp.lb[X]])
    rows = np.zeros_like(C)
    rows[:, R] = C[:, R] + C[:, X] @ S
    rows[np.abs(rows) < 1e-12] = 0.0
    return rows, d - C[:, X] @ s


@njit(cache=True)
def _enqueue(j, lower, col_ptr, col_row, col_val, queue, queued, head, count):
    """Queue the rows whose minimum activity rises when the lower (else upper) bound of z_j is tightened."""
    for k in range(col_ptr[j], col_ptr[j + 1]):
        i = col_row[k]
        affected = col_val[k] > 0 if lower else col_val[k] < 0
        if affected and not queued[i]:
            queue[(head + count) % queue.size] = i
            queued[i] = True
            count += 1
    return count


@njit(cache=True)
def _finish(feasible, queue, queued, head, count):
    """Clear the queue; the propagation is complete if it was empty."""
    complete = feasible and count == 0
    for _ in range(count):
        queued[queue[head]] = False
        head = (head + 1) % queue.size
    return feasible, complete


@njit(cache=True)
def _propagate(row_ptr, row_col, row_val, col_ptr, col_row, col_val, d, binary, binary_idx, fixed, lb, ub,
               queue, queued, all_rows):
    """Algorithm 3 in place on lb, ub and fixed, from all rows or the rows of the new fixings."""
    m = d.size
    head = count = 0

    # Fixings of the node
    for p in range(binary_idx.size):
        value = fixed[p]
        if value == FREE:
            continue
        j = binary_idx[p]
        if value < lb[j] or value > ub[j]:
            return _finish(False, queue, queued, head, count)
        if value > lb[j]:
            lb[j] = value
            if not all_rows:
                count = _enqueue(j, True, col_ptr, col_row, col_val, queue, queued, head, count)
        if value < ub[j]:
            ub[j] = value
            if not all_rows:
                count = _enqueue(j, False, col_ptr, col_row, col_val, queue, queued, head, count)

    if all_rows:
        for i in range(m):
            queue[i] = i
            queued[i] = True
        count = m

    work, max_work = 0, WORK * row_val.size
    while count > 0 and work < max_work:
        i = queue[head]
        head = (head + 1) % m
        count -= 1
        queued[i] = False
        start, end = row_ptr[i], row_ptr[i + 1]
        work += end - start

        # Minimum activity (11)
        activity = 0.0
        for k in range(start, end):
            j, c = row_col[k], row_val[k]
            activity += c * (lb[j] if c > 0 else ub[j])
        if activity > d[i] + FEAS_TOL * max(1.0, abs(d[i])):
            return _finish(False, queue, queued, head, count)

        # Tightened bounds (12)
        for k in range(start, end):
            j, c = row_col[k], row_val[k]
            if c > 0:
                new = (d[i] - (activity - c * lb[j])) / c
                if binary[j]:
                    new = np.floor(new + INT_TOL)
                if new < lb[j] - FEAS_TOL * max(1.0, abs(lb[j])):
                    return _finish(False, queue, queued, head, count)
                new = max(new, lb[j])
                step = ub[j] - new
                if step > 0 and (binary[j] or step > MIN_STEP * max(1.0, abs(ub[j]))):
                    ub[j] = new
                    count = _enqueue(j, False, col_ptr, col_row, col_val, queue, queued, head, count)
            else:
                new = (d[i] - (activity - c * ub[j])) / c
                if binary[j]:
                    new = np.ceil(new - INT_TOL)
                if new > ub[j] + FEAS_TOL * max(1.0, abs(ub[j])):
                    return _finish(False, queue, queued, head, count)
                new = min(new, ub[j])
                step = new - lb[j]
                if step > 0 and (binary[j] or step > MIN_STEP * max(1.0, abs(lb[j]))):
                    lb[j] = new
                    count = _enqueue(j, True, col_ptr, col_row, col_val, queue, queued, head, count)

    # Binaries fixed by their bounds
    for p in range(binary_idx.size):
        j = binary_idx[p]
        if ub[j] == 0.0:
            fixed[p] = 0.0
        elif lb[j] == 1.0:
            fixed[p] = 1.0
    return _finish(True, queue, queued, head, count)


class BoundPropagation:
    """Propagation on the rows of one form: "sparse" ([G; A; -A]), "condensed" or "full" (both)."""

    def __init__(self, miqp: MIQP, form: str = "sparse"):
        rows, rhs = [], []
        if form in ("sparse", "full"):
            A, G = miqp.A.toarray(), miqp.G.toarray()
            rows += [G, A, -A]
            rhs += [miqp.h, miqp.b, -miqp.b]
        if form in ("condensed", "full"):
            C, d = condensed_rows(miqp)
            rows.append(C)
            rhs.append(d)
        rows = csr_array(np.vstack(rows))
        columns = rows.tocsc()
        i64 = lambda a: a.astype(np.int64)
        n_rows = rows.shape[0]
        self.binary_idx = i64(miqp.binary_idx)
        binary = np.zeros(miqp.n, dtype=np.bool_)
        binary[self.binary_idx] = True
        self._data = (i64(rows.indptr), i64(rows.indices), rows.data.astype(float), i64(columns.indptr),
                      i64(columns.indices), columns.data.astype(float), np.concatenate(rhs).astype(float), binary,
                      self.binary_idx)
        self._queue = (np.empty(n_rows, dtype=np.int64), np.zeros(n_rows, dtype=np.bool_))

    def propagate_node(self, fixed: np.ndarray, lb: np.ndarray, ub: np.ndarray, all_rows: bool) -> tuple[bool, bool]:
        """Propagate a node in place; returns (feasible, complete)."""
        return _propagate(*self._data, fixed, lb, ub, *self._queue, all_rows)

    def propagate(self, lb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Tightened root bounds (lb, ub), or None if infeasible."""
        lb, ub = lb.astype(float), ub.astype(float)
        feasible, _ = _propagate(*self._data, np.full(self.binary_idx.size, FREE), lb, ub, *self._queue, True)
        return (lb, ub) if feasible else None
