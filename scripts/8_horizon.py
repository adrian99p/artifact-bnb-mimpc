"""Figure 10: runtime against the prediction horizon of B&B without components, with propagation and completion, and
with propagation and the reduction, against Gurobi MIQP."""

from mibnb.benchmarks import BENCHMARKS
from mibnb.bnb.config import BnBConfig
from mibnb.experiments import PROPAGATION, by_solver, cached, run, shared_runs
from mibnb.plots import runtimes
from mibnb.plots.style import BLUE, DARK, GREEN, ORANGE, save

TITLES = {"obstacle_avoidance": "Obstacle avoidance", "soft_walls": "Soft walls"}
HORIZONS = {"obstacle_avoidance": [10, 15, 20, 25, 30, 35], "soft_walls": [20, 25, 30, 35]}
SERIES = {"Gurobi MIQP": (BLUE, "s"), "B&B": (DARK, "o"), "B&B, P+C": (GREEN, "^"), "B&B, P+R": (ORANGE, "D")}


def main():
    panels = {}
    for benchmark, title in TITLES.items():
        form = PROPAGATION[benchmark]
        configs = {"B&B": BnBConfig(), "B&B, P+C": BnBConfig(propagation=form, completion=True),
                   "B&B, P+R": BnBConfig(propagation=form, qp="DQPR")}
        names = {"Gurobi MIQP": "gurobi", **{label: config.name for label, config in configs.items()}}

        # The other horizons: Gurobi MIQP and the three configurations, timed together
        own = BENCHMARKS[benchmark](seed=0).N
        others = [N for N in HORIZONS[benchmark] if N != own]

        def compute():
            return {N: run(benchmark, ["gurobi", *configs.values()], N=N) for N in others}

        by_horizon = {int(N): by_solver(records) for N, records in cached(f"8_horizon_{benchmark}", compute).items()}

        # The benchmark's own horizon: the shared run of scripts 6 and 7
        by_horizon[own] = shared_runs(benchmark)

        panels[title] = {N: {label: runs[name] for label, name in names.items()} for N, runs in by_horizon.items()}
    save(runtimes.horizon(panels, SERIES), "8_horizon.pdf")


if __name__ == "__main__":
    main()
