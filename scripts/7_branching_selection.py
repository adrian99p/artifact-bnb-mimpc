"""Figure 9 and Table 6: every branching rule and node selection without components, with propagation and completion,
and with propagation and the reduction, against Gurobi MIQP and BnB-DAQP."""

from itertools import product

from mibnb.bnb.config import BnBConfig
from mibnb.experiments import PROPAGATION, gmean_ratio, shared_runs
from mibnb.plots import runtimes, tables
from mibnb.plots.style import BLUE, RED, save

TITLES = {"obstacle_avoidance": "Obstacle avoidance", "soft_walls": "Soft walls"}
BRANCHING = ("MF", "FF", "PC", "RE")
SELECTION = ("BFS", "DFS", "DTB", "PLG")
VARIANTS = ("none", "P+C", "P+R")


def labelled(runs: dict[str, list[dict]], form: str) -> dict[str, list[dict]]:
    """The runs of the references and of every rule and selection, the latter labelled as "MF-BFS P+C"."""
    out = {"gurobi": runs["gurobi"], "bnb-daqp": runs["bnb-daqp"]}
    for branching, selection in product(BRANCHING, SELECTION):
        rule = dict(branching=branching, selection=selection)
        configs = (BnBConfig(**rule), BnBConfig(**rule, propagation=form, completion=True),
                   BnBConfig(**rule, propagation=form, qp="DQPR"))
        for variant, config in zip(VARIANTS, configs):
            out[f"{branching}-{selection} {variant}"] = runs[config.name]
    return out


def main():
    runs = {TITLES[b]: labelled(shared_runs(b), PROPAGATION[b]) for b in TITLES}
    cells = {(b, s): tuple(f"{b}-{s} {variant}" for variant in VARIANTS) for b, s in product(BRANCHING, SELECTION)}

    # Figure 9: runtimes of every rule and selection, with the reference solvers on the left
    references = {"Gurobi\nMIQP": ("gurobi", BLUE), "BnB-\nDAQP": ("bnb-daqp", RED)}
    save(runtimes.grid(runs, cells, references), "7_branching_selection.pdf")

    # Table 6: with best-first node selection, total nodes and geometric-mean speedups over Gurobi MIQP
    header = ["Benchmark", "Rule", "Nodes, none", "Nodes, P+C", "Nodes, P+R", "Speedup, none", "Speedup, P+C",
              "Speedup, P+R"]
    rows = []
    for title, r in runs.items():
        gurobi = r["gurobi"]
        for k, (label, name) in enumerate((("Gurobi MIQP", "gurobi"), ("BnB-DAQP", "bnb-daqp"))):
            speedup = gmean_ratio(r[name], gurobi)
            rows.append([title if k == 0 else "", label, f"{sum(x['nodes'] for x in r[name]):,}", "", "",
                         f"{speedup:.{1 if speedup >= 0.1 else 2}f}", "", ""])
        for branching in BRANCHING:
            names = cells[branching, "BFS"]
            rows.append(["", branching, *(f"{sum(x['nodes'] for x in r[name]):,}" for name in names),
                         *(f"{gmean_ratio(r[name], gurobi):.1f}" for name in names)])
    tables.save("Table 6: Total node counts over 20 instances per benchmark and geometric-mean speedups over Gurobi "
                "MIQP, with best-first node selection.", header, rows, "7_branching_selection.txt")


if __name__ == "__main__":
    main()
