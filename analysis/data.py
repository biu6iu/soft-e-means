"""loads SIFT1M straight from its .fvecs files"""
from pathlib import Path

import numpy as np

SIFT = Path(__file__).resolve().parent.parent / "data" / "sift"


def load_sift(name):
    """name is "base" (the 1,000,000 training vectors) or "query" (the 10,000 test vectors)"""
    # each vector is stored as its length (an int32) followed by that many float32 values
    raw = np.fromfile(SIFT / f"sift_{name}.fvecs", dtype=np.int32)
    d = raw[0]
    rows = raw.reshape(-1, d + 1)
    assert (rows[:, 0] == d).all(), f"sift_{name}.fvecs: not every vector has length {d}"
    # float64, so KMeans works at the same precision as e-means
    return rows[:, 1:].view(np.float32).astype(np.float64)
