"""Soft walls MI-MPC benchmark (Marcucci and Tedrake, 2021, Sec. IX)."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import linprog
from scipy.sparse import csr_array

from mibnb.benchmarks.base import Benchmark, Layout
from mibnb.problem import MIQP

# Parameters
M_C = M_P = 1.0
GRAVITY = 10.0
LENGTH = 1.0
DT = 0.05
D = 0.5
KAPPA = 100.0
GAMMA = 10.0
X_UB = np.array([D, np.pi / 10, 1.0, 1.0])
X_LB = -X_UB
U_UB = 1.0
Q = np.eye(4)
R = np.eye(1)
KICK_MIN, KICK_MAX = 0.8, 1.0

# Dynamics of x = (q, theta, q_dot, theta_dot), linearized and discretized by forward Euler
A_C = np.zeros((4, 4))
A_C[0, 2] = A_C[1, 3] = 1.0
A_C[2, 1] = M_P * GRAVITY / M_C
A_C[3, 1] = (M_C + M_P) * GRAVITY / (M_C * LENGTH)

B_C_U = np.array([[0.0], [0.0], [1.0 / M_C], [1.0 / (M_C * LENGTH)]])
B_C_CHI = np.array([
    [0.0, 0.0],
    [0.0, 0.0],
    [0.0, 0.0],
    [-1.0 / (M_P * LENGTH), 1.0 / (M_P * LENGTH)],
])

A_X = np.eye(4) + DT * A_C
B_U = DT * B_C_U
B_CHI = DT * B_C_CHI

# Contact model of the left and right wall: phi = C_PEN x - D, phi_dot = C_RATE x, psi = C_FORCE x - KAPPA D
C_PEN = np.array([
    [-1.0, LENGTH, 0.0, 0.0],
    [1.0, -LENGTH, 0.0, 0.0],
])
C_RATE = np.array([
    [0.0, 0.0, -1.0, LENGTH],
    [0.0, 0.0, 1.0, -LENGTH],
])
C_FORCE = KAPPA * C_PEN + GAMMA * C_RATE


def box_range(C: np.ndarray, offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Smallest and largest value of C x + offset over the state bounds."""
    return (np.minimum(C * X_LB, C * X_UB).sum(axis=1) + offset,
            np.maximum(C * X_LB, C * X_UB).sum(axis=1) + offset)


# The bars in (25)
PEN_LB, PEN_UB = box_range(C_PEN, -D)
RATE_LB, RATE_UB = box_range(C_RATE)
FORCE_LB = KAPPA * PEN_LB + GAMMA * RATE_LB
FORCE_UB = KAPPA * PEN_UB + GAMMA * RATE_UB


def contact_law(x: np.ndarray) -> np.ndarray:
    """Contact force of each wall at states x: psi where phi >= 0 and psi >= 0, else 0."""
    pen = x @ C_PEN.T - D
    f = x @ C_FORCE.T - KAPPA * D
    return np.where((pen >= 0) & (f >= 0), f, 0.0)


@cache
def terminal() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LQR terminal cost and maximal positive invariant set."""
    Q_N = solve_discrete_are(A_X, B_U, Q, R)
    K = np.linalg.solve(R + B_U.T @ Q_N @ B_U, B_U.T @ Q_N @ A_X)
    A_cl = A_X - B_U @ K

    H0 = np.vstack([np.eye(4), -np.eye(4), -K, K, C_PEN])
    h0 = np.r_[X_UB, -X_LB, U_UB, U_UB, D, D]

    H, h, rows = H0, h0, H0

    while True:
        rows = rows @ A_cl
        new = []
        for a, b in zip(rows, h0):
            result = linprog(-a, A_ub=H, b_ub=h, bounds=[(None, None)] * 4, method="highs")
            if -result.fun > b + 1e-9:
                new.append((a, b))

        if not new:
            return 0.5 * (Q_N + Q_N.T), H, h

        H = np.vstack([H, [a for a, _ in new]])
        h = np.r_[h, [b for _, b in new]]


@dataclass(frozen=True)
class SoftWalls(Benchmark):
    """Inverted pendulum with compliant walls and binary contact modes."""

    name = "soft_walls"
    seed: int = 0
    N: int = 20

    @property
    def layout(self) -> Layout:
        return Layout(self.N, nx=4, nu=1, nd=4, nchi=2)

    def initial_state(self) -> np.ndarray:
        """Upright at rest with a kick to the cart of random sign and magnitude."""
        rng = np.random.default_rng(self.seed)
        return np.array([0.0, 0.0, rng.choice([-1.0, 1.0]) * rng.uniform(KICK_MIN, KICK_MAX), 0.0])

    def problem(self, x0: np.ndarray) -> MIQP:
        L, N = self.layout, self.N
        Q_N, H_N, h_N = terminal()

        # Bounds
        lb = np.r_[np.tile(X_LB, N + 1), np.full(N, -U_UB), np.zeros(N * (L.nd + L.nchi))]
        ub = np.r_[np.tile(X_UB, N + 1), np.full(N, U_UB), np.ones(N * L.nd), np.tile(FORCE_UB, N)]
        lb[L.x(0)] = ub[L.x(0)] = x0

        # Dynamics
        A = np.zeros((4 * N, L.n))
        b = np.zeros(4 * N)

        for i in range(N):
            rows = slice(4 * i, 4 * (i + 1))
            A[rows, L.x(i + 1)] = np.eye(4)
            A[rows, L.x(i)] = -A_X
            A[rows, L.u(i)] = -B_U
            A[rows, L.chi(i)] = -B_CHI

        # Contact constraints (25)
        G = np.zeros((16 * N + h_N.size, L.n))
        h = np.zeros(G.shape[0])

        for i in range(N):
            x = L.x(i)

            for w in range(2):
                d_phi = L.delta(i)[w]
                d_f = L.delta(i)[2 + w]
                chi = L.chi(i)[w]
                c_pen, c_f = C_PEN[w], C_FORCE[w]
                pen_lb, pen_ub = PEN_LB[w], PEN_UB[w]
                f_lb, f_ub = FORCE_LB[w], FORCE_UB[w]
                gamma_rate = GAMMA * RATE_UB[w]

                rows = [
                    ([*x, d_phi], [*c_pen, -pen_ub], D),
                    ([*x, d_phi], [*-c_pen, -pen_lb], -D - pen_lb),
                    ([*x, d_f], [*c_f, -f_ub], KAPPA * D),
                    ([*x, d_f], [*-c_f, -f_lb], -KAPPA * D - f_lb),
                    ([chi, d_phi], [1.0, -f_ub], 0.0),
                    ([chi, d_f], [1.0, -f_ub], 0.0),
                    ([*x, d_phi, chi], [*c_f, gamma_rate, -1.0], gamma_rate + KAPPA * D),
                    ([*x, d_f, chi], [*-c_f, -f_lb, 1.0], -f_lb - KAPPA * D),
                ]

                r = 16 * i + 8 * w
                for s, (cols, values, rhs) in enumerate(rows):
                    G[r + s, cols] = values
                    h[r + s] = rhs

        # Terminal constraints
        G[16 * N:, L.x(N)] = H_N
        h[16 * N:] = h_N

        # Objective
        P = np.zeros((L.n, L.n))
        for i in range(N):
            x, u = L.x(i), L.u(i)
            P[np.ix_(x, x)] = 2 * Q
            P[np.ix_(u, u)] = 2 * R

        x = L.x(N)
        P[np.ix_(x, x)] = 2 * Q_N

        return MIQP(
            P=csr_array(P),
            q=np.zeros(L.n),
            A=csr_array(A),
            b=b,
            G=csr_array(G),
            h=h,
            lb=lb,
            ub=ub,
            binary_idx=L.binary_idx,
            meta={"benchmark": self.name, "layout": L},
        )
