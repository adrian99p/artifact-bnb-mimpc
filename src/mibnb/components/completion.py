"""Artifact completion (Algorithm 2) of the cost-free binary groups, Section 3.2."""

import numpy as np
from numba import njit

from mibnb.problem import MIQP


def find_groups(miqp: MIQP) -> list[np.ndarray]:
    """Exactly-one blocks and lone binaries among the cost-free binaries (6), blocks first."""
    binary = miqp.binary_idx
    P_binary = miqp.P[:, binary].toarray()
    free = binary[(miqp.q[binary] == 0.0) & np.all(P_binary == 0.0, axis=0)]

    A = miqp.A.toarray()
    n_equalities = np.count_nonzero(A, axis=0)
    is_free = np.zeros(A.shape[1], dtype=bool)
    is_free[free] = True

    lone = [np.array([i], dtype=int) for i in free if n_equalities[i] == 0]

    blocks = []
    for row, rhs in zip(A, miqp.b):
        cols = np.flatnonzero(row)
        if (
            cols.size >= 2
            and rhs == 1.0
            and np.all(row[cols] == 1.0)
            and np.all(is_free[cols])
            and np.all(n_equalities[cols] == 1)
        ):
            blocks.append(cols)

    return blocks + lone


@njit(cache=True)
def _complete(z, lb, ub, member_ptr, cols, is_block, row_ptr, rows, sub_ptr, sub, G_ptr, G_idx, G_val, h, tol,
              slack, target):
    """Algorithm 2 in place on z."""
    for g in range(member_ptr.size - 1):
        m0, n = member_ptr[g], member_ptr[g + 1] - member_ptr[g]

        # Skip integral groups
        fractional = False
        for p in range(m0, m0 + n):
            v = z[cols[p]]
            if abs(v - np.round(v)) > tol:
                fractional = True
                break
        if not fractional:
            continue

        # Slack s = h - G z of the rows the group touches
        r0, n_rows = row_ptr[g], row_ptr[g + 1] - row_ptr[g]
        for i in range(n_rows):
            r = rows[r0 + i]
            s = h[r]
            for k in range(G_ptr[r], G_ptr[r + 1]):
                s -= G_val[k] * z[G_idx[k]]
            slack[i] = s

        # Candidates (7), nearest first
        order = np.argsort(-z[cols[m0:m0 + n]], kind="mergesort")
        nearer = 1.0 if z[cols[m0]] > 0.5 else 0.0
        for c in range(n if is_block[g] else 2):
            if is_block[g]:
                for j in range(n):
                    target[j] = 0.0
                target[order[c]] = 1.0
            else:
                target[0] = nearer if c == 0 else 1.0 - nearer

            # Node bounds (9)
            fits = True
            for j in range(n):
                column = cols[m0 + j]
                if target[j] < lb[column] - tol or target[j] > ub[column] + tol:
                    fits = False
                    break

            # Row slack (9)
            if fits:
                base = sub_ptr[g]
                for i in range(n_rows):
                    change = 0.0
                    for j in range(n):
                        change += sub[base + i * n + j] * (target[j] - z[cols[m0 + j]])
                    if change > slack[i] + tol:
                        fits = False
                        break

            if fits:
                for j in range(n):
                    z[cols[m0 + j]] = target[j]
                break


class ArtifactCompletion:
    """Artifact completion of the cost-free binary groups of an MIQP."""

    def __init__(self, miqp: MIQP, tol: float = 1e-6):
        self.tol = tol
        self.groups = groups = find_groups(miqp)

        # Members of each group
        sizes = np.array([g.size for g in groups], dtype=np.int64)
        self._member_ptr = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self._cols = np.concatenate(groups).astype(np.int64)
        self._is_block = sizes > 1

        # Rows of G each group touches, and G[rows, group] row by row
        G = miqp.G
        columns = G.tocsc()
        touched = [np.unique(columns[:, g].indices) for g in groups]
        self._row_ptr = np.concatenate([[0], np.cumsum([t.size for t in touched])]).astype(np.int64)
        self._rows = np.concatenate(touched).astype(np.int64)
        subs = [G[t][:, g].toarray().ravel() for t, g in zip(touched, groups)]
        self._sub_ptr = np.concatenate([[0], np.cumsum([s.size for s in subs])]).astype(np.int64)
        self._sub = np.concatenate(subs)
        self._G = (G.indptr.astype(np.int64), G.indices.astype(np.int64), G.data, np.asarray(miqp.h, dtype=float))

        # Buffers
        self._slack = np.empty(max(t.size for t in touched))
        self._target = np.empty(max(sizes))

    def complete(self, z: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
        """Completed copy of z within the node bounds lb, ub."""
        z_c = np.array(z, dtype=float)
        _complete(z_c, lb, ub, self._member_ptr, self._cols, self._is_block, self._row_ptr, self._rows,
                  self._sub_ptr, self._sub, *self._G, self.tol, self._slack, self._target)
        return z_c
