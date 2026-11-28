"""The MIQP as a Gurobi model, and Gurobi MIQP, the reference solver of Section 7.1."""

from dataclasses import dataclass
from functools import cache
from math import inf
from time import perf_counter

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from mibnb.problem import MIQP, SolveStatus

STATUS = {
    GRB.OPTIMAL: SolveStatus.OPTIMAL,
    GRB.INFEASIBLE: SolveStatus.INFEASIBLE,
    GRB.INF_OR_UNBD: SolveStatus.INFEASIBLE,
    GRB.CUTOFF: SolveStatus.CUTOFF,
    GRB.TIME_LIMIT: SolveStatus.TIME_LIMIT,
}

PARAMS = {              # Gurobi MIQP
    "FeasibilityTol": 1e-9,
    "IntFeasTol": 1e-6,
    "MIPGap": 0.0,
    "MIPGapAbs": 1e-9,
    "OptimalityTol": 1e-9,
    "Threads": 1,
    "TimeLimit": 60.0,
}


@cache
def default_env() -> gp.Env:
    """Shared Gurobi environment without output."""
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    return env


def status_from_gurobi(code: int) -> SolveStatus:
    return STATUS.get(code, SolveStatus.FAILURE)


def gurobi_model(miqp: MIQP, params: dict, integer: bool = False) -> tuple[gp.Model, gp.MVar]:
    """Gurobi model of the MIQP, with the binaries relaxed to [0, 1] unless integer."""
    model = gp.Model(env=default_env())
    for name, value in params.items():
        model.setParam(name, value)

    vtype = np.full(miqp.n, GRB.CONTINUOUS)
    if integer:
        vtype[miqp.binary_idx] = GRB.BINARY

    z = model.addMVar(miqp.n, lb=miqp.lb, ub=miqp.ub, vtype=vtype)
    model.addConstr(miqp.A @ z == miqp.b)
    model.addConstr(miqp.G @ z <= miqp.h)
    model.setObjective(0.5 * z @ miqp.P @ z + miqp.q @ z + miqp.constant)
    model.update()
    return model, z


@dataclass(frozen=True, slots=True)
class GurobiResult:
    status: SolveStatus
    objective: float
    z: np.ndarray | None
    runtime: float
    nodes: int


def solve_with_gurobi(miqp: MIQP, params: dict | None = None, integer: bool = True) -> GurobiResult:
    """Gurobi MIQP (or its relaxation unless integer), timing optimize() only."""
    model, z = gurobi_model(miqp, PARAMS | (params or {}), integer=integer)
    with model:
        start = perf_counter()
        model.optimize()
        runtime = perf_counter() - start

        found = model.SolCount > 0
        return GurobiResult(
            status=status_from_gurobi(model.Status),
            objective=model.ObjVal if found else inf,
            z=z.X if found else None,
            runtime=runtime,
            nodes=int(model.NodeCount),
        )
