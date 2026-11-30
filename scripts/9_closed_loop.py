"""Figure 10 and Table 7: solve times along closed-loop trajectories of Gurobi MIQP and of B&B without components,
with propagation and completion, and with propagation and the reduction, every sampled MIQP solved from scratch."""

from math import isclose

import numpy as np

from mibnb.benchmarks import BENCHMARKS
from mibnb.benchmarks.obstacle_avoidance import DT as OA_DT
from mibnb.benchmarks.soft_walls import DT as SW_DT
from mibnb.bnb.config import BnBConfig
from mibnb.experiments import PROPAGATION, REPEATS, SEEDS, TOL, by_solver, cached, solve
from mibnb.plots import runtimes, tables
from mibnb.plots.style import BLUE, DARK, GREEN, ORANGE, save
from mibnb.problem import SolveStatus

TITLES = {"obstacle_avoidance": "Obstacle avoidance", "soft_walls": "Soft walls"}
STEPS = 40                                                       # Obstacle avoidance ends earlier, on arrival
PERIODS = {"obstacle_avoidance": 1e3 * OA_DT, "soft_walls": 1e3 * SW_DT}     # Sampling periods [ms]
INT_TOL = 1e-7                                                   # Tighter: 1e-6 accepts a wrong incumbent on soft walls
SERIES = {"Gurobi MIQP": (BLUE, "s"), "B&B": (DARK, "o"), "B&B, P+C": (GREEN, "^"), "B&B, P+R": (ORANGE, "D")}


def closed_loop(benchmark: str, seed: int, solvers: dict) -> list[dict]:
    """One closed-loop run: every solver solves the MIQP of each step, its median-runtime result of REPEATS kept;
    the state of Gurobi MIQP's first predicted step is the next state."""
    bench = BENCHMARKS[benchmark](seed=seed)
    x, records = bench.initial_state(), []
    for step in range(STEPS):
        miqp = bench.problem(x)
        results = {name: sorted((solve(miqp, solver) for _ in range(REPEATS)), key=lambda r: r.runtime)[REPEATS // 2]
                   for name, solver in solvers.items()}
        optimum = results["gurobi"].objective
        for name, r in results.items():
            records.append(dict(seed=seed, step=step, solver=name, objective=r.objective, runtime=r.runtime,
                                nodes=r.nodes, correct=r.status is SolveStatus.OPTIMAL
                                and isclose(r.objective, optimum, rel_tol=TOL, abs_tol=TOL)))
        x = results["gurobi"].z[bench.layout.x(1)]
        if benchmark == "obstacle_avoidance" and x[4] >= 1.0 - 1e-6:     # Arrived: the arrival row is then infeasible
            break
    return records


def main():
    panels = {}
    for benchmark, title in TITLES.items():
        form = PROPAGATION[benchmark]
        configs = {"B&B": BnBConfig(int_tol=INT_TOL),
                   "B&B, P+C": BnBConfig(propagation=form, completion=True, int_tol=INT_TOL),
                   "B&B, P+R": BnBConfig(propagation=form, qp="DQPR", int_tol=INT_TOL)}
        solvers = {"gurobi": "gurobi", **{config.name: config for config in configs.values()}}

        def compute():
            for config in configs.values():         # Compiled code loaded outside the timing
                solve(BENCHMARKS[benchmark](seed=SEEDS[0]).instance(), config)
            records = []
            for seed in SEEDS:
                records += closed_loop(benchmark, seed, solvers)
                print(f"{benchmark} seed {seed}: done", flush=True)
            return records

        runs = by_solver(cached(f"9_closed_loop_{benchmark}", compute))
        names = {"Gurobi MIQP": "gurobi", **{label: config.name for label, config in configs.items()}}
        panels[title] = ({label: runs[name] for label, name in names.items()}, PERIODS[benchmark])

    # Figure 10: the distribution of the solve times, and their median per time step
    save(runtimes.closed_loop(panels, SERIES), "9_closed_loop.pdf")

    # Table 7: median and largest solve time, and the share of instants solved within the sampling period
    rows = []
    for title, (by_label, period) in panels.items():
        ms = {label: 1e3 * np.array([r["runtime"] for r in runs]) for label, runs in by_label.items()}
        rows += [[f"{title}, dt = {period:g} ms", *([""] * len(ms))],
                 ["  Median [ms]", *(f"{np.median(t):.1f}" for t in ms.values())],
                 ["  Largest [ms]", *(f"{t.max():.1f}" for t in ms.values())],
                 ["  Within dt [%]", *(f"{100 * np.mean(t <= period):.1f}" for t in ms.values())]]
    tables.save("Table 7: Closed-loop solve times and share of solves within the sampling period.",
                ["", *SERIES], rows, "9_closed_loop.txt")


if __name__ == "__main__":
    main()
