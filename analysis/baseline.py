"""run scikit-learn's k-means from the same initial centroids as e-means, for every epoch budget and seed"""
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent.parent
CENTROIDS = ROOT / "results" / "centroids"
K = 256
TS = [1, 2, 3, 5, 10]
SEEDS = [1, 2, 3]


def read_header(path):
    header = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            key, value = line[1:].strip().split("=")
            header[key] = value
    return header


train = np.loadtxt(ROOT / "data" / "sift_train.csv", delimiter=",")

for seed in SEEDS:
    init_path = CENTROIDS / f"init_seed{seed}.csv"
    if not init_path.exists():
        print(f"skipping seed {seed}: no {init_path.name} (run train with this seed first)")
        continue
    # use the same training rows as the e-means run that wrote the initial centroids
    n = int(read_header(init_path)["n"])
    x = train[:n]
    init = np.loadtxt(init_path, delimiter=",")

    for T in TS:
        km = KMeans(n_clusters=K, init=init, n_init=1, max_iter=T, tol=0, algorithm="lloyd")
        km.fit(x)
        header = f"method=kmeans\nseed={seed}\nT={T}\nk={K}\nn={n}"
        np.savetxt(CENTROIDS / f"kmeans_T{T}_seed{seed}.csv", km.cluster_centers_,
                   fmt="%.17g", delimiter=",", header=header, comments="# ")
        print(f"seed {seed}, T={T}: training MSE {km.inertia_ / n:.1f} ({km.n_iter_} iterations)")
