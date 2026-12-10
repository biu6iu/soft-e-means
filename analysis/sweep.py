"""the c_tau sweep: hard e-means and soft e-means at several temperature scales, keeping each run's log under its c_tau"""
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 1
T = 10
TAU_SCALES = [0, 0.003, 0.01, 0.03, 0.1] 
CANDIDATES = [0.003, 0.01, 0.03]         

SWEEP = ROOT / "results" / "sweep"
(SWEEP / "centroids").mkdir(parents=True, exist_ok=True)

RUN_DIR = SWEEP / "run"
RUN_DIR.mkdir(exist_ok=True)
if not (RUN_DIR / "data").exists():
    os.symlink(ROOT / "data", RUN_DIR / "data")


def final_training_mse(log):
    for line in log.splitlines():
        if line.startswith("last-epoch mean: training MSE"):
            return float(line.split()[-1])


for tau_scale in TAU_SCALES:
    log_path = SWEEP / f"ctau{tau_scale}_seed{SEED}.txt"
    if log_path.exists():
        print(f"c_tau={tau_scale}: already done")
        continue
    print(f"c_tau={tau_scale}, T={T}, seed={SEED}", flush=True)
    result = subprocess.run([str(ROOT / "build" / "train"), str(tau_scale), str(T), str(SEED)],
                            cwd=RUN_DIR, check=True, capture_output=True, text=True)
    print(result.stdout, end="")
    log_path.write_text(result.stdout)
    method = "hard" if tau_scale == 0 else "soft"
    shutil.move(RUN_DIR / "results" / "centroids" / f"{method}_T{T}_seed{SEED}.csv",
                SWEEP / "centroids" / f"ctau{tau_scale}_seed{SEED}.csv")

print(f"\nfinal training MSE (last-epoch mean), T={T}, seed={SEED}:")
mses = {tau_scale: final_training_mse((SWEEP / f"ctau{tau_scale}_seed{SEED}.txt").read_text())
        for tau_scale in TAU_SCALES}
for tau_scale, mse in mses.items():
    print(f"  c_tau={tau_scale}: {mse:.1f}")
best = min(CANDIDATES, key=lambda tau_scale: mses[tau_scale])
print(f"selection rule (lowest among {CANDIDATES}): c_tau = {best}")
