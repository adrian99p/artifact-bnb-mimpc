"""Figures 4 and 5: the optimal trajectories of the benchmark instances, and Table 2: their sizes."""

import numpy as np

from mibnb.benchmarks import ObstacleAvoidance, SoftWalls
from mibnb.benchmarks.obstacle_avoidance import DT as OA_DT
from mibnb.benchmarks.soft_walls import DT as SW_DT
from mibnb.components.completion import find_groups
from mibnb.gurobi import solve_with_gurobi
from mibnb.plots import benchmarks, tables
from mibnb.plots.style import save
from mibnb.problem import MIQP

SEEDS = range(20)


def sizes(miqp: MIQP, dt: float) -> dict[str, object]:
    """One column of Table 2."""
    binary = miqp.binary_idx
    cost_free = int(np.sum((miqp.q[binary] == 0.0) & (abs(miqp.P[:, binary]).sum(axis=0) == 0.0)))   # (6)

    groups = find_groups(miqp)
    blocks = [g for g in groups if g.size > 1]
    lone = [g for g in groups if g.size == 1]
    groups_text = f"{len(blocks)} blocks of {blocks[0].size}" if blocks else f"{len(lone)} lone"

    return {
        "Horizon N": miqp.meta["layout"].N,
        "Sampling period dt [s]": f"{dt:g}",
        "Variables": miqp.n,
        "Binaries": miqp.n_binary,
        "Cost-free binaries": cost_free,
        "Groups": groups_text,
        "Equalities": miqp.A.shape[0],
        "Inequalities": miqp.G.shape[0],
        "Instances": len(SEEDS),
    }


def main():
    # Figure 4: obstacle avoidance, every instance solved by Gurobi MIQP
    oa = [ObstacleAvoidance(seed=seed).instance() for seed in SEEDS]
    oa_solutions = [solve_with_gurobi(miqp).z for miqp in oa]
    save(benchmarks.obstacle_avoidance(oa[0], oa_solutions), "4_benchmarks_obstacle_avoidance.pdf")

    # Figure 5: soft walls, every instance solved by Gurobi MIQP
    sw = [SoftWalls(seed=seed).instance() for seed in SEEDS]
    sw_solutions = [solve_with_gurobi(miqp).z for miqp in sw]
    save(benchmarks.soft_walls(sw[0], sw_solutions), "4_benchmarks_soft_walls.pdf")

    # Table 2: one column per benchmark
    oa_column, sw_column = sizes(oa[0], OA_DT), sizes(sw[0], SW_DT)
    rows = [[label, oa_column[label], sw_column[label]] for label in oa_column]
    tables.save("Table 2: Benchmark horizons, sampling periods, MIQP sizes, and cost-free binaries and groups.",
                ["", "Obstacle avoidance", "Soft walls"], rows, "4_benchmarks.txt")


if __name__ == "__main__":
    main()
