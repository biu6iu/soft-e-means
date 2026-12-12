"""tunes c_tau with GridSearchCV on a validation split of the training set"""
from pathlib import Path

import numpy as np
from sklearn.model_selection import GridSearchCV, ShuffleSplit

from softemeans import SoftEMeans

ROOT = Path(__file__).resolve().parent.parent
K = 256
TUNE_T = 10
TUNE_SEED = 1
CANDIDATES = [0.003, 0.01, 0.03, 0.1]

# 90/10 split
SPLIT = ShuffleSplit(n_splits=1, test_size=0.1, random_state=0)


def tune(X):
    search = GridSearchCV(SoftEMeans(k=K, T=TUNE_T, seed=TUNE_SEED), {"tau_scale": CANDIDATES},
                          cv=SPLIT, refit=False)
    search.fit(X)
    validation_mse = dict(zip(CANDIDATES, -search.cv_results_["mean_test_score"]))

    fit_rows, validation_rows = next(SPLIT.split(X))
    # hard e-means on the same split for reference only
    hard = SoftEMeans(k=K, T=TUNE_T, tau_scale=0.0, seed=TUNE_SEED).fit(X[fit_rows])
    validation_mse[0.0] = -hard.score(X[validation_rows])

    print(f"validation MSE, T={TUNE_T}, seed={TUNE_SEED}:")
    for tau_scale in sorted(validation_mse):
        role = "candidate" if tau_scale in CANDIDATES else "reference"
        print(f"  c_tau={tau_scale}: {validation_mse[tau_scale]:.1f} ({role})")
    best = search.best_params_["tau_scale"]
    print(f"chosen (lowest validation MSE among {CANDIDATES}): c_tau = {best}")
    return best


if __name__ == "__main__":
    X = np.loadtxt(ROOT / "data" / "sift_train.csv", delimiter=",")
    tune(X)
