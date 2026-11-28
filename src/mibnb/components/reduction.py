"""Cost-free reduction of the node QP (21) and fitting of the removed binaries (Algorithm 4), Section 4."""

import numpy as np
from numba import njit
from scipy.sparse import csr_array

from mibnb.components.completion import find_groups
from mibnb.problem import MIQP


def implied_rows(G: np.ndarray, h: np.ndarray, groups: list[np.ndarray], tol: float = 1e-9) -> np.ndarray:
    """Rows with several members of one block that a row with a single group binary implies via the block's sum."""
    binaries = np.array([j for group in groups for j in group], dtype=int)
    others = np.setdiff1d(np.arange(G.shape[1]), binaries)
    n_binaries = np.count_nonzero(G[:, binaries], axis=1)
    single = np.flatnonzero(n_binaries == 1)
    implied = []
    for r in np.flatnonzero(n_binaries > 1):
        for group in groups:
            members = group[G[r, group] != 0]
            if members.size != n_binaries[r] or np.ptp(G[r, members]) != 0:
                continue
            c = G[r, members[0]]
            row, rhs = G[r].copy(), h[r] - c        # Row minus c times the block's sum = 1
            row[group] -= c
            stronger = (np.all(np.abs(G[single][:, others] - row[others]) <= tol, axis=1) & (h[single] <= rhs + tol)
                        & np.all(G[single][:, binaries] >= row[binaries] - tol, axis=1))
            if np.any(stronger):
                implied.append(r)
    return np.array(implied, dtype=int)


@njit(cache=True)
def _node(lb, ub, removed, keep, group_ptr, Gw_ptr, Gw_idx, Gw_val, h, empty_rows, tol, lo, hi, h_v, lb_v, ub_v):
    """Bounds lo, hi of w and right-hand side h_v of the reduced QP at a node (17); False if infeasible."""
    for p in range(removed.size):
        lo[p], hi[p] = lb[removed[p]], ub[removed[p]]

    # Exactly-one row of each block
    for g in range(group_ptr.size - 1):
        a, b = group_ptr[g], group_ptr[g + 1]
        if b - a == 1:
            continue
        ones, open_ = 0.0, 0.0
        for p in range(a, b):
            ones += lo[p]
            open_ += hi[p]
        if ones > 1 or open_ == 0:
            return False
        if ones == 1:
            for p in range(a, b):
                hi[p] = lo[p]
        elif open_ == 1:
            for p in range(a, b):
                lo[p] = hi[p]

    # Each row relaxed over the bounds of w (17)
    for r in range(h.size):
        s = h[r]
        for k in range(Gw_ptr[r], Gw_ptr[r + 1]):
            c = Gw_val[k]
            s -= c * (lo[Gw_idx[k]] if c > 0 else hi[Gw_idx[k]])
        h_v[r] = s
    for r in empty_rows:
        if h_v[r] < -tol:
            return False
    for i in range(keep.size):
        lb_v[i], ub_v[i] = lb[keep[i]], ub[keep[i]]
    return True


@njit(cache=True)
def _fit(v, lo, hi, removed, keep, group_ptr, Gv_ptr, Gv_idx, Gv_val, h, col_ptr, col_row, col_val, tol, z, slack,
         lower, upper):
    """Algorithm 4: z from the reduced solution v and the fitted w; returns the number of groups without a fit."""
    for r in range(h.size):
        s = h[r] + tol
        for k in range(Gv_ptr[r], Gv_ptr[r + 1]):
            s -= Gv_val[k] * v[Gv_idx[k]]
        slack[r] = s

    # Interval of each binary (22)
    for p in range(removed.size):
        low, up = lo[p], hi[p]
        for k in range(col_ptr[p], col_ptr[p + 1]):
            bound = slack[col_row[k]] / col_val[k]
            if col_val[k] > 0:
                up = min(up, bound)
            else:
                low = max(low, bound)
        lower[p], upper[p] = low, up

    n_unfitted = 0
    for g in range(group_ptr.size - 1):
        a, b = group_ptr[g], group_ptr[g + 1]
        n_open = 0
        for p in range(a, b):
            n_open += hi[p] > lo[p]
        guess = 1.0 / max(n_open, 2)

        # Lone binary: an integer of its interval, else the end nearest an integer
        if b - a == 1:
            low, up = lower[a], upper[a]
            if low > up:
                z[removed[a]] = guess if hi[a] > lo[a] else lo[a]
                n_unfitted += 1
            elif low <= 0.0:
                z[removed[a]] = 0.0
            elif up >= 1.0:
                z[removed[a]] = 1.0
            else:
                z[removed[a]] = low if low <= 1.0 - up else up
            continue

        # Block without a fit (23): equal values on its open members
        total_lower, total_upper, crossed = 0.0, 0.0, False
        for p in range(a, b):
            total_lower += lower[p]
            total_upper += upper[p]
            crossed = crossed or lower[p] > upper[p]
        if crossed or total_lower > 1.0 or total_upper < 1.0:
            for p in range(a, b):
                z[removed[p]] = guess if hi[p] > lo[p] else lo[p]
            n_unfitted += 1
            continue

        # Block: the member that can be largest takes its largest value, the others fill up to one
        k, largest = a, -1.0
        for p in range(a, b):
            value = min(upper[p], 1.0 - (total_lower - lower[p]))
            if value > largest:
                k, largest = p, value
        total = 0.0
        for p in range(a, b):
            z[removed[p]] = largest if p == k else lower[p]
            total += z[removed[p]]
        for j in np.argsort(-upper[a:b], kind="mergesort"):
            p = a + j
            if p != k:
                step = min(upper[p] - z[removed[p]], 1.0 - total)
                z[removed[p]] += step
                total += step

    for i in range(keep.size):
        z[keep[i]] = v[i]
    return n_unfitted


class Reduction:
    """Split z = (v, w) with w the removable cost-free binary groups, and the reduced QP over v."""

    def __init__(self, miqp: MIQP, tol: float = 1e-8):
        self.miqp = miqp
        groups = find_groups(miqp)
        G, h = miqp.G.toarray(), miqp.h
        implied = implied_rows(G, h, groups)
        G, h = np.delete(G, implied, axis=0), np.delete(h, implied)

        # Groups without a row shared with another group binary (Section 4.1)
        group_binaries = np.array([j for group in groups for j in group], dtype=int)
        crowded = np.count_nonzero(G[:, group_binaries], axis=1) > 1
        self.groups = [group for group in groups if not np.any(G[crowded][:, group] != 0)]
        self.removed = np.array([j for group in self.groups for j in group], dtype=int)
        keep_mask = np.ones(miqp.n, dtype=bool)
        keep_mask[self.removed] = False
        self.keep = np.flatnonzero(keep_mask)

        # Cost and the equalities without w
        self.P_vv = miqp.P[self.keep, :][:, self.keep]
        self.q_v = miqp.q[self.keep]
        A = miqp.A.toarray()
        rows = ~np.any(A[:, self.removed] != 0, axis=1)
        self.A_v = csr_array(A[rows][:, self.keep])
        self.b_v = miqp.b[rows]

        # Pair rows of the lone binaries (20)
        pair_G, pair_h = [], []
        for group in self.groups:
            if group.size == 1:
                coef = G[:, group[0]]
                for r in np.flatnonzero(coef > 0):
                    for t in np.flatnonzero(coef < 0):
                        row = -coef[t] * G[r] + coef[r] * G[t]
                        if np.any(row[self.keep] != 0):
                            pair_G.append(row)
                            pair_h.append(-coef[t] * h[r] + coef[r] * h[t])
        if pair_G:
            G, h = np.vstack([G, pair_G]), np.concatenate([h, pair_h])

        # G_v v + G_w w <= h (16)
        self.G_v = csr_array(G[:, self.keep])
        G_w = G[:, self.removed]
        empty_rows = np.flatnonzero(~np.any(G[:, self.keep] != 0, axis=1))
        self.binary_idx = np.flatnonzero(np.isin(self.keep, miqp.binary_idx))

        # Kernel data and buffers
        i64, f64 = lambda a: np.ascontiguousarray(a, dtype=np.int64), lambda a: np.ascontiguousarray(a, dtype=float)
        sizes = np.array([group.size for group in self.groups], dtype=int)
        group_ptr = i64(np.concatenate([[0], np.cumsum(sizes)]))
        rows_w, columns_w = csr_array(G_w), csr_array(G_w).tocsc()
        self._node_data = (i64(self.removed), i64(self.keep), group_ptr, i64(rows_w.indptr), i64(rows_w.indices),
                           f64(rows_w.data), f64(h), i64(empty_rows), float(tol))
        self._fit_data = (i64(self.removed), i64(self.keep), group_ptr, i64(self.G_v.indptr), i64(self.G_v.indices),
                          f64(self.G_v.data), f64(h), i64(columns_w.indptr), i64(columns_w.indices),
                          f64(columns_w.data), float(tol))
        n_w, n_v, m = self.removed.size, self.keep.size, h.size
        self.lo, self.hi = np.zeros(n_w), np.ones(n_w)
        self._h_v, self._lb_v, self._ub_v = np.empty(m), np.empty(n_v), np.empty(n_v)
        self._fit_buffers = (np.empty(m), np.empty(n_w), np.empty(n_w))
        self.n_unfitted = 0

    def node_arrays(self, lb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Right-hand side and bounds (h_v, lb_v, ub_v) of the reduced QP at a node, or None if infeasible."""
        if not _node(lb, ub, *self._node_data, self.lo, self.hi, self._h_v, self._lb_v, self._ub_v):
            return None
        return self._h_v, self._lb_v, self._ub_v

    @property
    def reduced(self) -> MIQP:
        """Reduced QP (21) at the root."""
        h_v, lb_v, ub_v = self.node_arrays(self.miqp.lb.astype(float), self.miqp.ub.astype(float))
        return MIQP(P=self.P_vv, q=self.q_v, A=self.A_v, b=self.b_v, G=self.G_v, h=h_v.copy(), lb=lb_v.copy(),
                    ub=ub_v.copy(), binary_idx=self.binary_idx, constant=self.miqp.constant)

    def fit(self, v: np.ndarray) -> np.ndarray:
        """Full z from a solution v of the reduced QP at the node of the last node_arrays call."""
        z = np.empty(self.miqp.n)
        self.n_unfitted += _fit(np.asarray(v, dtype=float), self.lo, self.hi, *self._fit_data, z, *self._fit_buffers)
        return z
