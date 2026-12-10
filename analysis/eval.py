"""run e-means for every seed, epoch budget and temperature scale"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [1, 2, 3]
TS = [1, 2, 3, 5, 10]
TAU_SCALES = [0, 0.1]

# soft runs are saved as soft_T<T>_seed<s>.csv, so two positive values would overwrite each other
assert sum(tau_scale > 0 for tau_scale in TAU_SCALES) <= 1, "only one soft tau_scale is supported for now"

# optional max rows, if left empty, run on entire dataset
max_rows = sys.argv[1:2]

# save training mse logs
LOGS = ROOT / "results" / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

runs = [(seed, T, tau_scale) for seed in SEEDS for T in TS for tau_scale in TAU_SCALES]
for i, (seed, T, tau_scale) in enumerate(runs, start=1):
    print(f"run {i}/{len(runs)}: tau_scale={tau_scale}, T={T}, seed={seed}", flush=True)
    result = subprocess.run([str(ROOT / "build" / "train"), str(tau_scale), str(T), str(seed), *max_rows],
                            cwd=ROOT, check=True, capture_output=True, text=True)
    print(result.stdout, end="")
    method = "hard" if tau_scale == 0 else "soft"
    (LOGS / f"{method}_T{T}_seed{seed}.txt").write_text(result.stdout)
