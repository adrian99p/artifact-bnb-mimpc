"""DQP: Goldfarb-Idnani dual active-set QP solver with proximal-point iterations (Section 5.2), compiled with Numba.

The QP is solved in u with z = z_p + T u, which eliminates the equalities and makes the Hessian the identity. The
working set W has a QR factorization that is updated in place between solves.
"""

from math import inf

import numpy as np
from numba import njit
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse import csr_array

from mibnb.problem import MIQP, SolveStatus

_FASTMATH = {"reassoc", "nsz", "contract"}  # Lets LLVM vectorize dot products; inf comparisons stay exact
_STATUS = (SolveStatus.OPTIMAL, SolveStatus.INFEASIBLE, SolveStatus.MAX_ITER, SolveStatus.MAX_PROX_ITER,
           SolveStatus.CUTOFF)
_NO_ROWS = np.empty(0, dtype=np.int64)
_DMU_TOL = 1e-10    # A multiplier direction below this share of the largest one is rounding
_DEP_TOL = 1e-6     # Violation below which a row that depends on W, or was selected a third time, counts as satisfied


@njit(cache=True)
def _objective(z, P_ptr, P_idx, P_val, q, constant):
    """0.5 z' P z + q' z + constant, summed as MIQP.objective so that it gives the same value to the last bit."""
    y = np.empty(z.size)
    for i in range(z.size):
        s = 0.0
        for k in range(P_ptr[i], P_ptr[i + 1]):
            s += P_val[k] * z[P_idx[k]]
        y[i] = s
    return 0.5 * np.dot(z, y) + np.dot(q, z) + constant


@njit(cache=True, fastmath=_FASTMATH)
def _qr_drop(QT, TQT, R, k, pos):
    """Delete column pos from the k-column factors Q R (QT = Q', TQT = (T Q)') by Givens rotations; returns k - 1."""
    nr, n = QT.shape[1], TQT.shape[1]
    for c in range(pos + 1, k):
        for i in range(c + 1):
            R[i, c - 1] = R[i, c]
    for i in range(pos, k - 1):
        a, b = R[i, i], R[i + 1, i]
        if b != 0.0:
            r = np.hypot(a, b)
            cs, sn = a / r, b / r
            R[i, i], R[i + 1, i] = r, 0.0
            for l in range(i + 1, k - 1):
                x, y = R[i, l], R[i + 1, l]
                R[i, l], R[i + 1, l] = cs * x + sn * y, cs * y - sn * x
            for l in range(nr):
                x, y = QT[i, l], QT[i + 1, l]
                QT[i, l], QT[i + 1, l] = cs * x + sn * y, cs * y - sn * x
            for l in range(n):
                x, y = TQT[i, l], TQT[i + 1, l]
                TQT[i, l], TQT[i + 1, l] = cs * x + sn * y, cs * y - sn * x
    return k - 1


@njit(cache=True, fastmath=_FASTMATH)
def _qr_set(G_red, M, QT, TQT, R, W, in_W, k, W0, fresh):
    """Turn the factors of W[:k] into those of the rows W0 (all appended if fresh), leaving out dependent rows."""
    nr, n = G_red.shape[1], M.shape[1]
    for i in range(k):
        in_W[W[i]] = False
    if fresh:
        k = 0
    for j in W0:                                    # in_W marks the target rows
        in_W[j] = True
    for pos in range(k - 1, -1, -1):
        if in_W[W[pos]]:
            in_W[W[pos]] = False                    # Already there; in_W is left marking the rows to append
        else:
            k = _qr_drop(QT, TQT, R, k, pos)
            for i in range(pos, k):
                W[i] = W[i + 1]
    for j in W0:
        if not in_W[j]:
            continue
        in_W[j] = False
        if k == nr:
            continue
        g, q, tq = G_red[j], QT[k], TQT[k]
        g_sq = 0.0
        for l in range(nr):
            q[l] = g[l]
            g_sq += g[l] * g[l]
        for l in range(n):
            tq[l] = M[j, l]
        for i in range(k):
            R[i, k] = 0.0
        for _ in range(2):                          # Gram-Schmidt, twice
            for i in range(k):
                s = 0.0
                for l in range(nr):
                    s += QT[i, l] * q[l]
                for l in range(nr):
                    q[l] -= s * QT[i, l]
                for l in range(n):
                    tq[l] -= s * TQT[i, l]
                R[i, k] += s
        beta = 0.0
        for l in range(nr):
            beta += q[l] * q[l]
        if beta <= 1e-12 * g_sq:
            continue
        beta = np.sqrt(beta)
        for l in range(nr):
            q[l] /= beta
        for l in range(n):
            tq[l] /= beta
        R[k, k] = beta
        W[k] = j
        k += 1
    for i in range(k):
        in_W[W[i]] = True
    return k


@njit(cache=True, fastmath=_FASTMATH)
def _dqp_kernel(G_red, G_sq, M, h, h_shift, G_data, G_idx, G_ptr, z_p, q, D, eps,
                z, z_new, dz, W, in_W, skip, adds, k, QT, TQT, R, mu, u, du, y, dmu, q_red,
                max_prox_iter, max_iter, tol, prox_tol, cutoff, constant):
    """Proximal-point rounds of the dual active-set method; returns (status, k, n_kkt, n_prox), the solution in z_new.

    The cutoff stops once the prox objective, less the largest prox term over the bounds, exceeds it."""
    m, nr = G_red.shape
    n = z_p.shape[0]
    m_G = m - 2 * n
    T = G_red[m_G:m_G + n]  # Rows of the upper bounds
    n_kkt, n_prox = 0, 0
    skip[:] = False

    for _ in range(max_prox_iter):
        n_prox += 1
        adds[:] = 0
        exact = True    # False once a row is skipped with a raised multiplier

        # q_red = T' (q - eps D z), and the bound for the cutoff
        q_red[:] = 0.0
        bound = constant
        for i in range(n):
            c = q[i] - eps * D[i] * z[i]
            if c != 0.0:
                for l in range(nr):
                    q_red[l] += c * T[i, l]
            if cutoff < inf:
                s = max(h[m_G + i] - z[i], z[i] + h[m_G + n + i]) if D[i] != 0.0 else 0.0
                bound += c * z_p[i] + 0.5 * eps * D[i] * (z[i] * z[i] - s * s)

        # Starting working set with nonnegative multipliers
        while True:
            n_kkt += 1
            for i in range(k):                      # dmu = R^-T h_red[W]
                s = h[W[i]] - h_shift[W[i]]
                for l in range(i):
                    s -= R[l, i] * dmu[l]
                dmu[i] = s / R[i, i]
            for i in range(k):                      # y = -Q' q_red - dmu
                s = 0.0
                for l in range(nr):
                    s += QT[i, l] * q_red[l]
                y[i] = -s - dmu[i]
            for i in range(k - 1, -1, -1):          # mu = R^-1 y
                s = y[i]
                for l in range(i + 1, k):
                    s -= R[i, l] * mu[l]
                mu[i] = s / R[i, i]
            for l in range(nr):                     # u = -q_red - Q y
                u[l] = -q_red[l]
            for i in range(k):
                c = y[i]
                for l in range(nr):
                    u[l] -= c * QT[i, l]

            pos, mu_min = -1, 0.0
            for i in range(k):
                if mu[i] < mu_min:
                    pos, mu_min = i, mu[i]
            if pos < 0:
                break
            in_W[W[pos]] = False
            k = _qr_drop(QT, TQT, R, k, pos)
            for i in range(pos, k):
                W[i] = W[i + 1]

        if cutoff < inf and exact:
            s = bound
            for l in range(nr):
                s += (0.5 * u[l] + q_red[l]) * u[l]
            if s > cutoff:
                return 4, k, n_kkt, n_prox

        for i in range(n):                          # z = z_p + T u
            s = z_p[i]
            for l in range(nr):
                s += T[i, l] * u[l]
            z_new[i] = s

        for iteration in range(max_iter + 1):
            # Most violated row outside W, relative to max(1, |h|)
            j, viol = -1, -inf
            bar = tol if tol >= 0.0 else -inf
            for i in range(m_G):
                if in_W[i]:
                    continue
                s = -h[i]
                for p in range(G_ptr[i], G_ptr[i + 1]):
                    s += G_data[p] * z_new[G_idx[p]]
                if s > bar:
                    s /= max(1.0, abs(h[i]))
                    if s > viol and not (skip[i] and s <= _DEP_TOL):
                        j, viol = i, s
                        if s > bar and s >= 0.0:
                            bar = s
            for i in range(n):                      # Upper bounds
                r = m_G + i
                s = z_new[i] - h[r]
                if s > bar and not in_W[r]:
                    s /= max(1.0, abs(h[r]))
                    if s > viol and not (skip[r] and s <= _DEP_TOL):
                        j, viol = r, s
                        if s > bar and s >= 0.0:
                            bar = s
            for i in range(n):                      # Lower bounds
                r = m_G + n + i
                s = -z_new[i] - h[r]
                if s > bar and not in_W[r]:
                    s /= max(1.0, abs(h[r]))
                    if s > viol and not (skip[r] and s <= _DEP_TOL):
                        j, viol = r, s
                        if s > bar and s >= 0.0:
                            bar = s

            if viol <= tol:
                break
            if iteration == max_iter:
                return 2, k, n_kkt, n_prox
            if viol <= _DEP_TOL and adds[j] >= 2:
                skip[j] = True
                continue
            adds[j] += 1

            g = G_red[j]
            mu_j = 0.0
            while True:
                # Direction per unit increase of mu_j: y = -Q' g, dmu = R^-1 y, du = -g - Q y
                n_kkt += 1
                for i in range(k):
                    s = 0.0
                    for l in range(nr):
                        s += QT[i, l] * g[l]
                    y[i] = -s
                for i in range(k - 1, -1, -1):
                    s = y[i]
                    for l in range(i + 1, k):
                        s -= R[i, l] * dmu[l]
                    dmu[i] = s / R[i, i]
                for l in range(nr):
                    du[l] = -g[l]
                for l in range(n):                  # dz = T du = -T g - (T Q) y
                    dz[l] = -M[j, l]
                for i in range(k):
                    c = y[i]
                    for l in range(nr):
                        du[l] -= c * QT[i, l]
                    for l in range(n):
                        dz[l] -= c * TQT[i, l]

                g_d, g_u = 0.0, 0.0
                for l in range(nr):
                    g_d += g[l] * du[l]
                    g_u += g[l] * u[l]
                full_step = (h[j] - h_shift[j] - g_u) / g_d if g_d < -1e-12 * G_sq[j] else inf

                s = 0.0
                for i in range(k):
                    s = max(s, abs(dmu[i]))
                dmu_tol = _DMU_TOL * s
                pos, dual_step = -1, inf
                for i in range(k):
                    if dmu[i] < -dmu_tol:
                        s = -mu[i] / dmu[i]
                        if s < dual_step:
                            pos, dual_step = i, s

                step = min(full_step, dual_step)
                if step == inf:
                    if viol > _DEP_TOL:
                        return 1, k, n_kkt, n_prox
                    skip[j] = True                  # j depends on W and is violated by rounding only
                    if mu_j > 0.0:
                        exact = False
                    break

                for l in range(nr):
                    u[l] += step * du[l]
                for l in range(n):
                    z_new[l] += step * dz[l]
                for i in range(k):
                    mu[i] += step * dmu[i]
                mu_j += step

                if full_step <= dual_step:
                    # Append j: -du is the new direction and -y its column of R; reorthogonalize on cancellation
                    for i in range(k):
                        R[i, k] = -y[i]
                    if -g_d < 0.5 * G_sq[j]:
                        for i in range(k):
                            s = 0.0
                            for l in range(nr):
                                s += QT[i, l] * du[l]
                            for l in range(nr):
                                du[l] -= s * QT[i, l]
                            for l in range(n):
                                dz[l] -= s * TQT[i, l]
                            R[i, k] -= s
                    beta = 0.0
                    for l in range(nr):
                        beta += du[l] * du[l]
                    beta = np.sqrt(beta)
                    for l in range(nr):
                        QT[k, l] = -du[l] / beta
                    for l in range(n):
                        TQT[k, l] = -dz[l] / beta
                    R[k, k] = beta
                    W[k], mu[k], in_W[j] = j, mu_j, True
                    k += 1
                    if cutoff < inf and exact:
                        s = bound
                        for l in range(nr):
                            s += (0.5 * u[l] + q_red[l]) * u[l]
                        if s > cutoff:
                            return 4, k, n_kkt, n_prox
                    break

                in_W[W[pos]] = False
                k = _qr_drop(QT, TQT, R, k, pos)
                for i in range(pos, k):
                    W[i], mu[i] = W[i + 1], mu[i + 1]

        # Prox convergence: ||D (z_new - z)|| < prox_tol
        dist = 0.0
        for i in range(n):
            s = D[i] * (z_new[i] - z[i])
            dist += s * s
            z[i] = z_new[i]
        if np.sqrt(dist) < prox_tol and exact:
            return 0, k, n_kkt, n_prox

    return 3, k, n_kkt, n_prox


class DQP:
    """DQP on one QP; h = [h; ub; -lb] may change between solves, which keep the factors of the working set."""

    def __init__(self, miqp: MIQP, eps: float = 1e-4):
        self.miqp = miqp
        self.n_eq, self.n = miqp.A.shape
        self.eps = eps
        self.n_kkt, self.n_prox = 0, 0
        n, G = self.n, csr_array(miqp.G, dtype=float)

        # Bounds as rows: [G; I; -I] z <= [h; ub; -lb]
        self.A, self.b = miqp.A.toarray(), miqp.b
        self.h = np.hstack((miqp.h, miqp.ub, -miqp.lb))

        # Proximal term on the variables without cost, P + eps D > 0
        self.P0, self.q = miqp.P.toarray(), miqp.q
        self.D = (np.diag(self.P0) == 0.0).astype(float)
        self.P = self.P0 + eps * np.diag(self.D)

        # z = J w with J = L^-T, P = L L', directly from the diagonal if P is diagonal
        p = np.diag(self.P)
        if np.count_nonzero(self.P) == np.count_nonzero(p) and p.min(initial=inf) > 0.0:
            j = 1.0 / np.sqrt(p)
            self.J = np.diag(j)
            self.A_hat = self.A * j
        else:
            L = cholesky(self.P, lower=True)
            j = None
            self.J = solve_triangular(L.T, np.eye(n), lower=False)
            self.A_hat = self.A @ self.J

        # Equalities eliminated: w = w_p + N u
        Q, R = np.linalg.qr(self.A_hat.T, mode="complete")
        Q1 = Q[:, :self.n_eq]
        self.N = Q[:, self.n_eq:]
        R1 = R[:self.n_eq, :]
        t = solve_triangular(R1.T, self.b, lower=True)
        self.w_p = Q1 @ t

        # z = J (w_p + N u) = z_p + T u
        self.z_p = self.J @ self.w_p if j is None else j * self.w_p
        self.T = self.J @ self.N if j is None else j[:, None] * self.N

        # Rows in u: [G; I; -I] T u <= h - h_shift
        self.G_red = np.ascontiguousarray(np.vstack((G @ self.T, self.T, -self.T)))
        self.h_shift = np.hstack((G @ self.z_p, self.z_p, -self.z_p))
        self.G_sq = np.sum(self.G_red**2, axis=1)

        # Sparse G for the violation scan, and work arrays
        self._sparse = (G.data, G.indices.astype(np.int64), G.indptr.astype(np.int64))
        m, nr = self.G_red.shape
        self._M = np.ascontiguousarray(self.G_red @ self.T.T)  # Row j is T @ G_red[j]
        self._QT, self._TQT, self._R = np.empty((nr, nr)), np.empty((nr, n)), np.empty((nr, nr))
        self._W, self._in_W = np.empty(nr, dtype=np.int64), np.zeros(m, dtype=np.bool_)
        self._skip, self._adds = np.zeros(m, dtype=np.bool_), np.zeros(m, dtype=np.int64)
        self._vec = tuple(np.empty(nr) for _ in range(6))  # mu, u, du, y, dmu, q_red
        self._z, self._z_new, self._dz = np.empty(n), np.empty(n), np.empty(n)
        self._k, self._solves = 0, 0  # The factors of _W[:_k] stay valid between solves
        self._constant = miqp.constant + 0.5 * self.w_p @ self.w_p
        self.W = None  # Working set of the last optimal solve, for warm starts
        P = csr_array(miqp.P, dtype=float)
        self._objective = (P.indptr.astype(np.int64), P.indices.astype(np.int64), P.data, np.asarray(miqp.q, float),
                           float(miqp.constant))

    def solve(self, z0: np.ndarray = None, W0: list[int] = None, max_prox_iter: int = 100, max_iter: int = 1000,
              tol: float = 1e-8, prox_tol: float = 1e-6, cutoff: float = inf):
        """(status, z, objective) from the prox center z0 and working set W0; z and objective None unless optimal."""
        # Factors of W0 from those of the last solve, rebuilt every 64 solves
        W0 = W0 if W0 is not None else _NO_ROWS
        self._solves += 1
        k = _qr_set(self.G_red, self._M, self._QT, self._TQT, self._R, self._W, self._in_W, self._k, W0,
                    self._solves % 64 == 0)
        self.W = None

        self._z[:] = z0 if z0 is not None else 0.0
        status, k, n_kkt, n_prox = _dqp_kernel(
            self.G_red, self.G_sq, self._M, self.h, self.h_shift, *self._sparse, self.z_p, self.q, self.D, self.eps,
            self._z, self._z_new, self._dz, self._W, self._in_W, self._skip, self._adds, k, self._QT, self._TQT,
            self._R, *self._vec, max_prox_iter, max_iter, tol, prox_tol, cutoff, self._constant)
        self._k = k
        self.n_kkt += n_kkt
        self.n_prox += n_prox

        if status != 0:
            return _STATUS[status], None, None
        self.W = self._W[:k].copy()
        z = self._z_new.copy()
        return SolveStatus.OPTIMAL, z, _objective(z, *self._objective)
