"""Figure 8 and Tables 3, 4 and 5: propagation, completion and the cost-free reduction in B&B, and the node QP solver."""

from mibnb.benchmarks import BENCHMARKS
from mibnb.bnb.config import BnBConfig
from mibnb.components.reduction import Reduction
from mibnb.experiments import PROPAGATION, gmean_ratio, shared_runs
from mibnb.plots import runtimes, tables
from mibnb.plots.style import save

TITLES = {"obstacle_avoidance": "Obstacle avoidance", "soft_walls": "Soft walls"}


def components(form: str) -> dict[str, dict]:
    """Options of BnBConfig for no component, completion, propagation in the given form, and both."""
    return {"none": {}, "C": dict(completion=True), "P": dict(propagation=form),
            "P+C": dict(propagation=form, completion=True)}


def total(runs: list[dict], key: str) -> float:
    return sum(r[key] for r in runs)


def main():
    runs = {benchmark: shared_runs(benchmark) for benchmark in TITLES}

    # Figure 8: the components with Gurobi QP, and the cost-free reduction with DQP
    panels = {}
    for benchmark, title in TITLES.items():
        form = PROPAGATION[benchmark]
        variants = {"None": BnBConfig(), "C": BnBConfig(completion=True), "P": BnBConfig(propagation=form),
                    "P+C": BnBConfig(propagation=form, completion=True), "R": BnBConfig(qp="DQPR"),
                    "P+R": BnBConfig(qp="DQPR", propagation=form)}
        panels[title] = {label: runs[benchmark][config.name] for label, config in variants.items()}
    save(runtimes.ablation(panels), "6_ablation.pdf")

    # Table 3: total nodes with Gurobi QP and DQP as the solver of the original node QP
    header = ["", *(f"{TITLES[b]}, {solver}" for b in TITLES for solver in ("Gurobi QP", "DQP"))]
    rows = []
    for label in ("none", "C", "P", "P+C"):
        row = [label]
        for benchmark in TITLES:
            options = components(PROPAGATION[benchmark])[label]
            for qp in ("Gurobi", "DQP"):
                row.append(f"{total(runs[benchmark][BnBConfig(qp=qp, **options).name], 'nodes'):,}")
        rows.append(row)
    tables.save("Table 3: Total B&B node counts over the 20 instances with Gurobi QP and DQP as the node QP solver.",
                header, rows, "6_solver_dependence.txt")

    # Table 4: the forms of propagation, with completion
    header = ["Form", *(f"{TITLES[b]}, {column}" for b in TITLES for column in ("nodes", "us/node"))]
    rows = []
    for form in ("sparse", "condensed", "full"):
        row = [form.capitalize()]
        for benchmark in TITLES:
            r = runs[benchmark][BnBConfig(propagation=form, completion=True).name]
            row += [f"{total(r, 'nodes'):,}", f"{1e6 * total(r, 'propagation_time') / total(r, 'nodes'):.0f}"]
        rows.append(row)
    tables.save("Table 4: Total B&B node counts and propagation times per node; completion is enabled in all cases.",
                header, rows, "6_forms.txt")

    # Table 5: the original and the reduced node QP, with propagation, by Gurobi QP or DQP
    header = ["Benchmark", "QP", "Solver", "Var.", "Nodes", "It./QP", "us/QP", "ms", "Speedup"]
    rows = []
    for benchmark, title in TITLES.items():
        form = PROPAGATION[benchmark]
        miqp = BENCHMARKS[benchmark](seed=0).instance()
        variables = {"Original": miqp.n, "Reduced": Reduction(miqp).reduced.n}
        gurobi = runs[benchmark]["gurobi"]
        rows.append([title, "Gurobi MIQP", "", "", f"{total(gurobi, 'nodes'):,}", "", "",
                     f"{1e3 * total(gurobi, 'runtime'):,.0f}", f"{gmean_ratio(gurobi, gurobi):.1f}"])
        for qp, solver, config in (("Original", "Gurobi QP", BnBConfig(propagation=form, completion=True)),
                                   ("Original", "DQP", BnBConfig(qp="DQP", propagation=form, completion=True)),
                                   ("Reduced", "Gurobi QP", BnBConfig(qp="GurobiR", propagation=form)),
                                   ("Reduced", "DQP", BnBConfig(qp="DQPR", propagation=form))):
            r = runs[benchmark][config.name]
            qps = total(r, "qp_solves")
            rows.append(["", qp, solver, variables[qp], f"{total(r, 'nodes'):,}",
                         f"{total(r, 'qp_iterations') / qps:.0f}", f"{1e6 * total(r, 'qp_time') / qps:,.0f}",
                         f"{1e3 * total(r, 'runtime'):,.0f}", f"{gmean_ratio(r, gurobi):.1f}"])
    tables.save("Table 5: Original and reduced node QPs with propagation, using Gurobi QP or DQP, on 20 instances per "
                "benchmark; speedups over Gurobi MIQP.", header, rows, "6_node_qp.txt")


if __name__ == "__main__":
    main()
