"""convert the .fvecs files into plain csv files"""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"

def read_fvecs(path):
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]
    rows = raw.reshape(-1, d + 1)
    assert (rows[:, 0] == d).all(), f"{path}: not every vector has dimension {d}"
    return rows[:, 1:].view(np.float32)


for src, dst in [("sift_base.fvecs", "sift_train.csv"), ("sift_query.fvecs", "sift_test.csv")]:
    x = read_fvecs(DATA / "sift" / src)
    np.savetxt(DATA / dst, x, fmt="%g", delimiter=",")
    print(f"{dst}: {x.shape[0]} x {x.shape[1]}")
