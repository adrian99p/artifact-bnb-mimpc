"""Obstacle avoidance MI-MPC benchmark (Quirynen and Di Cairano, 2023, Sec. 7.1)."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_array

from mibnb.benchmarks.base import Benchmark, Layout
from mibnb.problem import MIQP

# Parameters
DT = 0.25
M = 10.0
X_LB = np.array([0.0, 0.0, -10.0, -10.0, 0.0])
X_UB = np.array([10.0, 10.0, 10.0, 10.0, 1.0])
U_LB = np.array([-5.0, -5.0])
U_UB = np.array([5.0, 5.0])
GOAL = np.array([8.0, 7.5, 0.0, 0.0])
Q = np.eye(4)
R = np.eye(2)

OBSTACLES = np.array([      # [xmin, xmax, ymin, ymax]
    [4.0, 6.0, 2.0, 5.0],
    [0.0, 3.5, 5.5, 7.5],
    [5.0, 7.0, 6.5, 8.5],
    [7.0, 9.0, 2.0, 5.0],
])

# Dynamics of x = (px, py, vx, vy, arrived), where the arrival binary of a stage adds to arrived
A_X = np.eye(5)
A_X[0, 2] = A_X[1, 3] = DT
B_U = np.zeros((5, 2))
B_U[2, 0] = B_U[3, 1] = DT
B_D = np.array([[0.0], [0.0], [0.0], [0.0], [1.0]])


@dataclass(frozen=True)
class ObstacleAvoidance(Benchmark):
    """Double-integrator path planning with rectangular obstacles and arrival binaries."""

    name = "obstacle_avoidance"
    seed: int = 0
    N: int = 15

    @property
    def layout(self) -> Layout:
        return Layout(self.N, nx=5, nu=2, nd=1 + 4 * len(OBSTACLES))

    def initial_state(self) -> np.ndarray:
        """Uniformly sampled obstacle-free position, at rest and not arrived."""
        rng = np.random.default_rng(self.seed)
        xmin, xmax, ymin, ymax = OBSTACLES.T
        while True:
            p = rng.uniform(X_LB[:2], X_UB[:2])
            if not np.any((xmin < p[0]) & (p[0] < xmax) & (ymin < p[1]) & (p[1] < ymax)):
                return np.r_[p, 0.0, 0.0, 0.0]

    def problem(self, x0: np.ndarray) -> MIQP:
        L, N = self.layout, self.N
        n_obs = len(OBSTACLES)

        # Bounds
        lb = np.r_[np.tile(X_LB, N + 1), np.tile(U_LB, N), np.zeros(N * L.nd)]
        ub = np.r_[np.tile(X_UB, N + 1), np.tile(U_UB, N), np.ones(N * L.nd)]
        lb[L.x(0)] = ub[L.x(0)] = x0

        # Dynamics and arrival
        A = np.zeros((5 * N + 1 + n_obs * N, L.n))
        b = np.zeros(A.shape[0])

        for i in range(N):
            rows = slice(5 * i, 5 * (i + 1))
            A[rows, L.x(i + 1)] = np.eye(5)
            A[rows, L.x(i)] = -A_X
            A[rows, L.u(i)] = -B_U
            A[rows, L.delta(i)[:1]] = -B_D
            A[5 * N, L.delta(i)[0]] = 1.0

        b[5 * N:] = 1.0

        # Goal constraints
        G_goal = np.zeros((8 * N, L.n))
        h_goal = np.zeros(8 * N)

        for i in range(N):
            s, g = L.x(i + 1)[:4], L.x(i + 1)[4]
            r = 8 * i
            G_goal[r:r + 4, s] = np.eye(4)
            G_goal[r:r + 4, g] = M
            h_goal[r:r + 4] = GOAL + M

            G_goal[r + 4:r + 8, s] = -np.eye(4)
            G_goal[r + 4:r + 8, g] = M
            h_goal[r + 4:r + 8] = M - GOAL

        # Obstacle constraints
        G_obs = np.zeros((8 * n_obs * N, L.n))
        h_obs = np.zeros(8 * n_obs * N)

        for i in range(N):
            px, py = L.x(i + 1)[:2]

            for j, (xmin, xmax, ymin, ymax) in enumerate(OBSTACLES):
                d1, d2, d3, d4 = L.delta(i)[1 + 4 * j:5 + 4 * j]
                k = i * n_obs + j
                r = 8 * k

                # Rows of (24)
                rows = [
                    ([px, d1], [-1, -M], -xmin),
                    ([px, d1], [1, M], xmin + M),
                    ([px, d2], [-1, M], M - xmax),
                    ([px, d2], [1, -M], xmax),
                    ([py, d4], [-1, M], M - ymax),
                    ([py, d3], [1, M], ymin + M),
                    ([px, d3, d4], [-1, M, M], M - xmin),
                    ([px, d3, d4], [1, M, M], xmax + M),
                ]

                for s, (cols, values, rhs) in enumerate(rows):
                    G_obs[r + s, cols] = values
                    h_obs[r + s] = rhs

                A[5 * N + 1 + k, [d1, d2, d3, d4]] = 1.0

        # Objective: arrival time, control effort and goal tracking
        P = np.zeros((L.n, L.n))
        q = np.zeros(L.n)
        c = (N + 1) * (GOAL @ Q @ GOAL)

        for i in range(N):
            u = L.u(i)
            P[np.ix_(u, u)] = 2 * R
            q[L.delta(i)[0]] = i

        for i in range(N + 1):
            s = L.x(i)[:4]
            P[np.ix_(s, s)] = 2 * Q
            q[s] = -2 * Q @ GOAL

        return MIQP(
            P=csr_array(P),
            q=q,
            A=csr_array(A),
            b=b,
            G=csr_array(np.vstack([G_goal, G_obs])),
            h=np.r_[h_goal, h_obs],
            lb=lb,
            ub=ub,
            binary_idx=L.binary_idx,
            constant=c,
            meta={"benchmark": self.name, "layout": L, "obstacles": OBSTACLES, "goal": GOAL},
        )
