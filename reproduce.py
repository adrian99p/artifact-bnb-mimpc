"""Run every script of the paper in order: python reproduce.py"""

import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "1_artifact",
    "2_genuine",
    "3_reduction",
    "4_benchmarks",
    "5_root",
    "6_ablation",
    "6_costs",
    "7_branching_selection",
    "8_horizon",
    "9_closed_loop",
    ]

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"      # One BLAS thread, as for the paper's timings

for name in SCRIPTS:
    print(f"=== scripts/{name}.py", flush=True)
    subprocess.run([sys.executable, Path(__file__).parent / "scripts" / f"{name}.py"], check=True)
