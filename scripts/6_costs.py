"""Table 1: time per call of the components and of the node QP; and the reduced node QPs of Section 5.3."""

from time import perf_counter

from mibnb.benchmarks import BENCHMARKS
from mibnb.bnb.config import BnBConfig
from mibnb.bnb.solver import BnBSolver
from mibnb.experiments import PROPAGATION, REPEATS, SEEDS, cached, shared_runs
from mibnb.plots import tables

TITLES = {"obstacle_avoidance": "Obstacle avoidance", "soft_walls": "Soft walls"}


def timed(function, total: list):
    """function with its calls counted and timed in total = [calls, seconds]."""
    def wrapper(*args):
        start = perf_counter()
        result = function(*args)
        total[1] += perf_counter() - start
        total[0] += 1
        return result
    return wrapper


def measure(benchmark: str) -> dict:
    """Calls and seconds of completion (B&B, P+C), and of the right-hand side and the fit of the reduced node QP,
    with its node QPs, proximal-point iterations and groups without a fit (B&B, P+R), over all instances and
    repeats."""
    form = PROPAGATION[benchmark]
    completion, rhs, fit, qps, prox, unfitted = [0, 0.0], [0, 0.0], [0, 0.0], 0, 0, 0
    for seed in SEEDS:
        miqp = BENCHMARKS[benchmark](seed=seed).instance()
        for _ in range(REPEATS):
            solver = BnBSolver(miqp, BnBConfig(propagation=form, completion=True))
            solver.completion.complete = timed(solver.completion.complete, completion)
            solver.solve()

            solver = BnBSolver(miqp, BnBConfig(propagation=form, qp="DQPR"))
            reduction = solver.qp.reduction
            reduction.node_arrays = timed(reduction.node_arrays, rhs)
            reduction.fit = timed(reduction.fit, fit)
            result = solver.solve()
            qps += result.qp_solves
            prox += solver.qp.solver.n_prox
            unfitted += result.unfitted
    D = solver.qp.solver.D          # The variables without cost in the reduced QP, regularized by DQP
    return dict(completion=completion, rhs=rhs, fit=fit, qps=qps, prox=prox, unfitted=unfitted,
                singular=int(D.sum()), n=int(D.size))


def main():
    table1, section53 = {}, {}
    for benchmark, title in TITLES.items():
        def compute():
            measure(benchmark)          # Compiled code loaded outside the timing
            return measure(benchmark)
        costs = cached(f"6_costs_{benchmark}", compute)
        runs = shared_runs(benchmark)
        form = PROPAGATION[benchmark]

        # Table 1: the node QP by Gurobi QP without and with the components, and the components per call [us]
        qp = [1e6 * sum(r["qp_time"] for r in runs[c.name]) / sum(r["qp_solves"] for r in runs[c.name])
              for c in (BnBConfig(), BnBConfig(completion=True), BnBConfig(propagation=form),
                        BnBConfig(propagation=form, completion=True))]
        propagation = [1e6 * sum(r["propagation_time"] for r in runs[c.name]) / sum(r["nodes"] for r in runs[c.name])
                       for c in (BnBConfig(propagation=form), BnBConfig(propagation=form, completion=True),
                                 BnBConfig(propagation=form, qp="DQPR"))]
        per_call = {key: 1e6 * costs[key][1] / costs[key][0] for key in ("completion", "rhs", "fit")}
        table1[title] = [f"{min(qp):,.0f}-{max(qp):,.0f}", f"{min(propagation):.0f}-{max(propagation):.0f}",
                         f"{per_call['completion']:.0f}", f"{per_call['rhs']:.0f}", f"{per_call['fit']:.0f}"]

        # Section 5.3: the reduced node QP solved by DQP in B&B, P+R
        section53[title] = [f"{costs['singular']} of {costs['n']}", f"{costs['prox'] / costs['qps']:.1f}",
                            costs["unfitted"]]

    labels = ["Node QP", "Propagation, per node", "Completion", "Reduced right-hand side", "Fit"]
    tables.save("Table 1: Time per call for the components and time per node QP solve with Gurobi's dual simplex "
                "method, in us.", ["", *TITLES.values()],
                [[label, *(column[k] for column in table1.values())] for k, label in enumerate(labels)],
                "6_costs.txt")
    labels = ["Variables without cost (regularized)", "Proximal-point iterations per node QP", "Groups without a fit"]
    tables.save("Section 5.3: the reduced node QP solved by DQP in B&B with propagation and the reduction (P+R).",
                ["", *TITLES.values()],
                [[label, *(column[k] for column in section53.values())] for k, label in enumerate(labels)],
                "6_costs_reduced_qp.txt")


if __name__ == "__main__":
    main()
