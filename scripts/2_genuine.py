"""Figure 2: the soft-wall example (14)-(15), its root binaries without and with full propagation."""

from dataclasses import replace
from math import inf

import numpy as np
from scipy.sparse import csr_array

from mibnb.components.propagation import BoundPropagation
from mibnb.plots.genuine import propagation_example
from mibnb.plots.style import save
from mibnb.problem import MIQP
from mibnb.qp.external import solve_relaxation

N, K, PUSH, P_MAX, V_MAX, U_MAX = 6, 1.0, 0.5, 10.0, 2.0, 1.0
P0S = np.array([-8.0, -6.0, -4.0, -2.0, 0.5, 1.0, 1.5, 2.0])     # Initial positions, at rest
INTEGRAL, ARTIFACT, GENUINE, FIXED = 0, 1, 2, 3
TOL = 1e-5          

# z = (p_0, v_0, u_0, f_0, d_0, ..., p_{N-1}, v_{N-1}, u_{N-1}, f_{N-1}, d_{N-1}, p_N, v_N)
P = lambda i: 5 * i
V = lambda i: 5 * i + 1
U = lambda i: 5 * i + 2
F = lambda i: 5 * i + 3
D = lambda i: 5 * i + 4


def get_example_MIQP(p0: float) -> MIQP:
    """Mass pushed toward a soft wall at p = 0 from rest at p0, with cost-free contact force f and binary d."""
    n, M = 5 * N + 2, K * P_MAX
    A, b, G, h = np.zeros((2 * N, n)), np.zeros(2 * N), np.zeros((5 * N, n)), np.zeros(5 * N)
    lb, ub, cost = np.zeros(n), np.zeros(n), np.zeros(n)
    lb[[P(0), V(0)]] = ub[[P(0), V(0)]] = p0, 0.0
    for i in range(N):
        A[2 * i, [P(i + 1), P(i), V(i)]] = 1.0, -1.0, -1.0              # Dynamics, the first 2 N equalities
        A[2 * i + 1, [V(i + 1), V(i), U(i), F(i)]] = 1.0, -1.0, -1.0, 1.0
        b[2 * i + 1] = PUSH
        G[5 * i, [P(i), D(i)]] = 1.0, -P_MAX                            # p <= P_MAX d
        G[5 * i + 1, [P(i), D(i)]] = -1.0, P_MAX                        # p >= -P_MAX (1 - d)
        G[5 * i + 2, [F(i), D(i)]] = 1.0, -M                            # f <= M d
        G[5 * i + 3, [F(i), P(i)]] = -1.0, K                            # f >= K p
        G[5 * i + 4, [F(i), P(i), D(i)]] = 1.0, -K, M                   # f <= K p + M (1 - d)
        h[[5 * i + 1, 5 * i + 4]] = P_MAX, M
        lb[[U(i), P(i + 1), V(i + 1)]] = -U_MAX, -P_MAX, -V_MAX
        ub[[U(i), P(i + 1), V(i + 1), F(i), D(i)]] = U_MAX, P_MAX, V_MAX, M, 1.0
        cost[[U(i), V(i + 1)]] = 2.0
    return MIQP(
        P=csr_array(np.diag(cost)), q=np.zeros(n), A=csr_array(A), b=b, G=csr_array(G), h=h, lb=lb, ub=ub,
        binary_idx=np.array([D(i) for i in range(N)]),
        meta={"n_dyn": 2 * N, "future_states": np.array([k for i in range(1, N + 1) for k in (P(i), V(i))])})


def solve_node(miqp: MIQP, lb: np.ndarray, ub: np.ndarray, fix: tuple[int, float] | None = None):
    """Bound and solution of the node with bounds lb, ub and optionally fix = (stage, value), by DAQP."""
    lb, ub = lb.copy(), ub.copy()
    if fix is not None:
        lb[D(fix[0])] = ub[D(fix[0])] = fix[1]
    z = solve_relaxation(replace(miqp, lb=lb, ub=ub), "daqp")
    return (inf, None) if z is None else (miqp.objective(z), z)


def root(miqp: MIQP, lb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values and classes of the binaries at the root with bounds lb, ub."""
    bound, z = solve_node(miqp, lb, ub)
    delta = z[miqp.binary_idx]
    classes = np.full(N, INTEGRAL)
    for i in range(N):
        if lb[D(i)] == ub[D(i)]:
            classes[i] = FIXED
        elif abs(delta[i] - np.round(delta[i])) > TOL:      # Genuine if both integral values raise the bound (8)
            rise = min(solve_node(miqp, lb, ub, (i, value))[0] for value in (0.0, 1.0)) - bound
            classes[i] = GENUINE if rise > 1e-6 else ARTIFACT
    return delta, classes


def main():
    # One row per initial position, one column per stage
    shape = (P0S.size, N)
    delta, classes = np.empty(shape), np.empty(shape, dtype=int)
    delta_p, classes_p = np.empty(shape), np.empty(shape, dtype=int)

    for k, p0 in enumerate(P0S):
        miqp = get_example_MIQP(p0)

        # Root as returned by DAQP
        delta[k], classes[k] = root(miqp, miqp.lb, miqp.ub)

        # Root after full propagation
        lb, ub = BoundPropagation(miqp, "full").propagate(miqp.lb, miqp.ub)
        delta_p[k], classes_p[k] = root(miqp, lb, ub)

    fig = propagation_example((delta, classes), (delta_p, classes_p), P0S, K, P_MAX, p_slice=-6.0)
    save(fig, "2_genuine.pdf")


if __name__ == "__main__":
    main()
