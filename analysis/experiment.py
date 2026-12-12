"""compare between soft assignment e-means, hard assignment e-means, and sklearn k-means"""
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from softemeans import SoftEMeans, squared_distances_to_nearest

ROOT = Path(__file__).resolve().parent.parent
K = 256
SEEDS = [1, 2, 3]
TS = [1, 2, 3, 5, 10]
SOFT_TAU_SCALE = 0.03  # chosen by tune.py 


def test_mse(X, centroids):
    """the score function"""
    return squared_distances_to_nearest(X, centroids)[1].mean()


if __name__ == "__main__":
    train = np.loadtxt(ROOT / "data" / "sift_train.csv", delimiter=",")
    test = np.loadtxt(ROOT / "data" / "sift_test.csv", delimiter=",")

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "scores.csv", "w") as f:
        f.write("method,T,seed,test_mse\n")
        for seed in SEEDS:
            for T in TS:
                hard = SoftEMeans(k=K, T=T, tau_scale=0.0, seed=seed).fit(train)
                soft = SoftEMeans(k=K, T=T, tau_scale=SOFT_TAU_SCALE, seed=seed).fit(train)
                assert np.array_equal(hard.initial_centroids_, soft.initial_centroids_)
                kmeans = KMeans(n_clusters=K, init=hard.initial_centroids_, n_init=1, max_iter=T, tol=0,
                                algorithm="lloyd").fit(train)

                for method, centroids in [("hard", hard.centroids_), ("soft", soft.centroids_),
                                          ("kmeans", kmeans.cluster_centers_)]:
                    mse = test_mse(test, centroids)
                    f.write(f"{method},{T},{seed},{mse:.6f}\n")
                    print(f"seed {seed}, T={T}, {method}: test MSE {mse:.1f}", flush=True)
                f.flush()
