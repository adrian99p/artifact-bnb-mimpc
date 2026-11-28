"""The timed experiments (Section 7.1): settings, timing of the solvers, and the shared run of scripts 6 to 8."""

import json
from collections.abc import Callable
from dataclasses import replace
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np

from mibnb.benchmarks import BENCHMARKS
from mibnb.bnb.config import BnBConfig
from mibnb.bnb.solver import solve_with_bnb
from mibnb.bnbdaqp import solve_with_bnbdaqp
from mibnb.gurobi import solve_with_gurobi
from mibnb.problem import SolveStatus

DATA = Path(__file__).resolve().parents[2] / "results" / "data"
SEEDS = range(20)           # The seeds of the instances, the same for every solver and configuration
REPEATS = 5                 # Runs per instance and solver; the median runtime is reported
TIME_LIMIT = 600.0          # Per run [s]
PROPAGATION = {"obstacle_avoidance": "sparse", "soft_walls": "full"}
TOL = 1e-6                  # Agreement with the objective of Gurobi MIQP

def cached(name: str, compute: Callable[[], object]):
    """The data in results/data/<name>.json, computed and saved there first if the file is missing."""
    path = DATA / f"{name}.json"
    if not path.exists():
        data = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    return json.loads(path.read_text())


def solve(miqp, solver: str | BnBConfig, time_limit: float = TIME_LIMIT):
    """Solve with Gurobi MIQP ("gurobi"), BnB-DAQP ("bnb-daqp") or B&B with the given configuration."""
    if solver == "gurobi":
        return solve_with_gurobi(miqp, {"TimeLimit": time_limit})
    if solver == "bnb-daqp":
        return solve_with_bnbdaqp(miqp, time_limit)
    return solve_with_bnb(miqp, replace(solver, time_limit=time_limit))


def run(benchmark: str, solvers: list[str | BnBConfig], **options) -> list[dict]:
    """The median-runtime result of every solver on every instance, the solvers timed round robin; the first solver
    must be "gurobi", whose objective each result is checked against. Options go to the benchmark (its horizon N)."""
    names = [s if isinstance(s, str) else s.name for s in solvers]
    first = BENCHMARKS[benchmark](seed=SEEDS[0], **options).instance()
    for solver in solvers:                          # Compiled code and libraries loaded outside the timing
        solve(first, solver, time_limit=10.0)

    records = []
    for seed in SEEDS:
        miqp = BENCHMARKS[benchmark](seed=seed, **options).instance()
        trials = [[] for _ in solvers]
        for _ in range(REPEATS):
            for solver, results in zip(solvers, trials):
                results.append(solve(miqp, solver))
        optimum = trials[0][0].objective
        for name, solver, results in zip(names, solvers, trials):
            r = sorted(results, key=lambda r: r.runtime)[REPEATS // 2]
            record = dict(seed=seed, solver=name, objective=r.objective, runtime=r.runtime, nodes=r.nodes,
                          correct=r.status is SolveStatus.OPTIMAL and isclose(r.objective, optimum, rel_tol=TOL,
                                                                              abs_tol=TOL))
            if isinstance(solver, BnBConfig):
                record |= dict(qp_solves=r.qp_solves, qp_iterations=r.qp_iterations, qp_time=r.qp_time,
                               propagation_time=r.propagation_time)
            records.append(record)
        print(f"{benchmark} seed {seed}: done", flush=True)
    return records


def configurations(form: str) -> list[BnBConfig]:
    """Every B&B configuration of the shared run: the components with Gurobi QP and DQP, the reduced node QP and
    the forms of propagation (script 6), and every branching rule and node selection (script 7)."""
    configs = []
    for qp in ("Gurobi", "DQP"):
        configs += [BnBConfig(qp=qp), BnBConfig(qp=qp, completion=True), BnBConfig(qp=qp, propagation=form),
                    BnBConfig(qp=qp, propagation=form, completion=True)]
    configs += [BnBConfig(qp="DQPR"), BnBConfig(qp="DQPR", propagation=form),
                BnBConfig(qp="GurobiR", propagation=form)]
    configs += [BnBConfig(propagation=f, completion=True) for f in ("sparse", "condensed", "full")]
    for branching, selection in product(("MF", "FF", "PC", "RE"),("BFS", "DFS", "DTB", "PLG")):
        rule = dict(branching=branching, selection=selection)
        configs += [BnBConfig(**rule), BnBConfig(**rule, propagation=form, completion=True),
                    BnBConfig(**rule, propagation=form, qp="DQPR")]
    return list({c.name: c for c in configs}.values())


def by_solver(records: list[dict]) -> dict[str, list[dict]]:
    """Records grouped by solver name, in the order of the seeds."""
    runs = {}
    for r in records:
        runs.setdefault(r["solver"], []).append(r)
    return runs


def shared_runs(benchmark: str) -> dict[str, list[dict]]:
    """The shared run of scripts 6 to 8 on one benchmark, by solver name: Gurobi MIQP, BnB-DAQP and every
    configuration, timed together so that a configuration has the same results in every figure and table."""
    solvers = ["gurobi", "bnb-daqp", *configurations(PROPAGATION[benchmark])]
    return by_solver(cached(f"benchmark_runs_{benchmark}", lambda: run(benchmark, solvers)))


def gmean_ratio(runs: list[dict], reference: list[dict], key: str = "runtime") -> float:
    """Geometric mean over the instances of the reference's value over the value: a speedup or a reduction."""
    v = {r["seed"]: r[key] for r in reference}
    return float(np.exp(np.mean([np.log(v[r["seed"]] / r[key]) for r in runs if r["seed"] in v])))
