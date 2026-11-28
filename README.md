# Artifact versus Genuine Fractionality in Branch-and-Bound for Mixed-Integer Model Predictive Control

Code for the article

> A. L. Pavlak, J.-M. Godhavn, and L. S. Imsland, "Artifact versus Genuine Fractionality in Branch-and-Bound for
> Mixed-Integer Model Predictive Control," submitted to *Optimal Control Applications and Methods*, 2026.

It contains the branch-and-bound (B&B) solver with artifact completion, bound propagation and the cost-free reduction,
the two benchmark problems, and the scripts behind the figures and tables.

## Installation

Python 3.14 and a Gurobi licence (Gurobi 13.0, free for academics: <https://www.gurobi.com/academia/>). The
dependencies are pinned in `pyproject.toml`.

```bash
python3.14 -m venv .venv           # Windows: py -3.14 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

Install with `-e`: the scripts write their output into `results/` of this folder.

## Reproducing the paper

```bash
python reproduce.py
```

runs every script in the order of their numbers, in about 1.5 h; each also runs on its own, for example
`python scripts/1_artifact.py`. Figures are written to `results/figures/`, tables as text to `results/tables/`.

| Script | Paper | Run time |
| --- | --- | --- |
| `1_artifact.py` | Figure 1 | seconds |
| `2_genuine.py` | Figure 2 | seconds |
| `3_reduction.py` | Figure 3 | seconds |
| `4_benchmarks.py` | Figures 4 and 5, Table 2 | seconds |
| `5_root.py` | Figures 6 and 7 | under 1 min |
| `6_ablation.py` | Figure 8, Tables 3, 4 and 5 | about 35 min |
| `6_costs.py` | Table 1, numbers of Section 5.3 | about 1 min |
| `7_branching_selection.py` | Figure 9, Table 6 | (uses the run of script 6) |
| `8_horizon.py` | Figure 10 | about 25 min |
| `9_closed_loop.py` | Figure 11, Table 7 | about 30 min |

Scripts 6 to 9 time the solvers (median over five runs per instance, Section 7.1). Their results are stored in
`results/data/`, and the scripts make the figures and tables from these files in seconds. Delete a file to run its
experiment again; scripts 6, 7 and 8 share the run in `benchmark_runs_*.json`, so that a configuration has the same
results in every figure and table. `reproduce.py` sets `OPENBLAS_NUM_THREADS=1`, as for the paper's timings (an
Intel Core Ultra 7 165U laptop on mains power); set it when running a timed script on its own. Runtimes depend on
the machine; node counts do not.

## Layout

- `src/mibnb/`
  - `problem.py`: the MIQP (2).
  - `components/`: artifact completion (Algorithm 2), bound propagation (Algorithm 3) and the cost-free reduction
    with the fit of the removed binaries (Section 4, Algorithm 4).
  - `bnb/`: the B&B (Algorithm 5), its branching rules, node selections and node QP solvers.
  - `qp/`: DQP (Section 5.2), and external QP solvers for Figures 1 to 3.
  - `benchmarks/`: obstacle avoidance and soft walls (Section 6).
  - `gurobi.py`, `bnbdaqp.py`: the reference solvers Gurobi MIQP and BnB-DAQP.
  - `experiments.py`: the settings and timing of the experiments.
  - `plots/`: figures and tables.
- `scripts/`: one script per figure or group of figures and tables.
- `results/`: the stored results (`data/`), figures and tables.

## Contact

Adrian L. Pavlak, Norwegian University of Science and Technology (NTNU), <adrian.l.pavlak@ntnu.no>
