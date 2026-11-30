"""Figures 5 and 6: artifact and genuine fractions at the root of the benchmarks, per QP solver and component."""

from dataclasses import replace

import numpy as np
from gurobipy import GRB

from mibnb.benchmarks import ObstacleAvoidance, SoftWalls
from mibnb.benchmarks.obstacle_avoidance import OBSTACLES
from mibnb.components.completion import ArtifactCompletion
from mibnb.components.propagation import BoundPropagation
from mibnb.components.reduction import Reduction
from mibnb.experiments import PROPAGATION
from mibnb.gurobi import PARAMS, gurobi_model, solve_with_gurobi
from mibnb.plots import root
from mibnb.plots.root import ARTIFACT, COST, GENUINE, INTEGRAL
from mibnb.plots.style import save
from mibnb.problem import MIQP
from mibnb.qp.dqp import DQP

SEEDS = range(20)
SOLVERS = {"gurobi": "Gurobi QP (dual simplex)", "DQP": "DQP (dual active set)"}
STAGES = ["QP", "C", "P", "P+C", "R", "P+R"]
DUAL_SIMPLEX = {"Method": 1}
FRAC_TOL = 1e-5             # A binary is fractional if it is farther than this from 0 and 1
CLASSIFY_TOL = 1e-9         # Relative rise of the root bound that makes a group genuine

# Figure 5: the obstacle-avoidance start (at rest, just left of obstacle 1), and the rows of the heatmaps
OA_X0 = np.array([3.8, 3.8, 0.0, 0.0, 0.0])
OA_ROWS = list(range(1 + 4 * len(OBSTACLES)))
OA_LABELS = ["Arrival", *[f"O{k + 1}-{side}" for k in range(len(OBSTACLES)) for side in "LRBA"]]
OA_SEPARATORS = [0.5 + 4 * k for k in range(len(OBSTACLES))]
SW_ROWS, SW_LABELS, SW_SEPARATORS = [0, 2, 1, 3], ["L-pen", "L-force", "R-pen", "R-force"], [1.5]


def solve_root(miqp: MIQP, solver: str) -> np.ndarray:
    """Root point returned by Gurobi QP (dual simplex) or DQP."""
    if solver == "gurobi":
        return solve_with_gurobi(miqp, DUAL_SIMPLEX, integer=False).z
    return DQP(miqp).solve()[1]


def propagate(miqp: MIQP) -> MIQP:
    """The MIQP with the bounds of its root after propagation."""
    lb, ub = BoundPropagation(miqp, PROPAGATION[miqp.meta["benchmark"]]).propagate(miqp.lb, miqp.ub)
    return replace(miqp, lb=lb, ub=ub)


def artifacts(miqp: MIQP, groups: list[np.ndarray]) -> np.ndarray:
    """Whether each group is an artifact: some integral value of it keeps the root bound (8)."""
    model, z = gurobi_model(miqp, PARAMS | DUAL_SIMPLEX)
    with model:
        model.optimize()
        bound = model.ObjVal
        tol = CLASSIFY_TOL * max(1.0, abs(bound))
        artifact = []
        for g in groups:
            found = False
            for value in (np.eye(g.size) if g.size > 1 else np.array([[0.0], [1.0]])):
                z[g].LB, z[g].UB = value, value
                model.optimize()
                if model.Status == GRB.OPTIMAL and model.ObjVal <= bound + tol:
                    found = True
                    break
            z[g].LB, z[g].UB = miqp.lb[g], miqp.ub[g]
            artifact.append(found)
    return np.array(artifact)


def classes(miqp: MIQP, z: np.ndarray, rows: list[int], groups: list[np.ndarray], artifact: np.ndarray) -> np.ndarray:
    """Class of each binary (rows: positions within a stage) and time step: integral, artifact, genuine or with cost."""
    L = miqp.meta["layout"]
    group_of = {j: k for k, g in enumerate(groups) for j in g}
    C = np.full((len(rows), L.N), INTEGRAL)
    for i in range(L.N):
        for r, offset in enumerate(rows):
            j = L.delta(i)[offset]
            if min(z[j], 1.0 - z[j]) > FRAC_TOL:
                k = group_of.get(j)
                C[r, i] = COST if k is None else (ARTIFACT if artifact[k] else GENUINE)
    return C


def counts(C: np.ndarray) -> tuple[int, int]:
    return int((C == ARTIFACT).sum()), int((C == GENUINE).sum())


def example(miqp: MIQP, rows: list[int]) -> dict:
    """Figure 5 for one instance: the root by Gurobi QP, with propagation, and with propagation and completion."""
    propagated = propagate(miqp)
    completion = ArtifactCompletion(propagated)
    artifact = artifacts(miqp, completion.groups)
    artifact_propagated = artifacts(propagated, completion.groups)

    z = solve_root(miqp, "gurobi")
    z_propagated = solve_root(propagated, "gurobi")
    z_completed = completion.complete(z_propagated, propagated.lb, propagated.ub)

    panels = []
    for point, art in ((z, artifact), (z_propagated, artifact_propagated), (z_completed, artifact_propagated)):
        C = classes(miqp, point, rows, completion.groups, art)
        panels.append((C, counts(C)))
    return dict(optimum=solve_with_gurobi(miqp).z, root=z, root_propagated=z_propagated, panels=panels)


def statistics(benchmark) -> list[dict]:
    """Figure 6 for one benchmark: the fractional binaries at the root of every instance, per solver and stage."""
    records = []
    for seed in SEEDS:
        miqp = benchmark(seed=seed).instance()
        rows = list(range(miqp.meta["layout"].nd))
        for propagated, problem in ((False, miqp), (True, propagate(miqp))):
            completion = ArtifactCompletion(problem)
            reduction = Reduction(problem)
            artifact = artifacts(problem, completion.groups)
            for solver in SOLVERS:
                z = solve_root(problem, solver)
                fitted = reduction.fit(solve_root(reduction.reduced, solver))
                points = {("P" if propagated else "QP"): z,
                          ("P+C" if propagated else "C"): completion.complete(z, problem.lb, problem.ub),
                          ("P+R" if propagated else "R"): fitted}
                for stage, point in points.items():
                    C = classes(problem, point, rows, completion.groups, artifact)
                    records.append(dict(solver=solver, stage=stage, artifact=int((C == ARTIFACT).sum()),
                                        genuine=int((C == GENUINE).sum()), cost=int((C == COST).sum())))
    return records


def main():
    # Figure 5: the root of one instance per benchmark, by Gurobi QP
    oa = ObstacleAvoidance(seed=0).problem(OA_X0)
    sw = SoftWalls(seed=0).instance()
    fig = root.root((oa, example(oa, OA_ROWS), OA_LABELS, OA_SEPARATORS),
                    (sw, example(sw, SW_ROWS), SW_LABELS, SW_SEPARATORS), "Gurobi QP")
    save(fig, "5_root.pdf")

    # Figure 6: over all instances, per QP solver and component
    panels = {"Obstacle avoidance": statistics(ObstacleAvoidance), "Soft walls": statistics(SoftWalls)}
    save(root.statistics(panels, SOLVERS, STAGES), "5_root_statistics.pdf")


if __name__ == "__main__":
    main()
