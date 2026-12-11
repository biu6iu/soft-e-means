import ctypes
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_array, check_is_fitted

LIBRARY = Path(__file__).resolve().parent.parent / "build" / "libsoftemeans.dylib"
_lib = ctypes.CDLL(str(LIBRARY))
_doubles = ctypes.POINTER(ctypes.c_double)
_handle = ctypes.c_void_p

# create declarations for ctype 
_lib.softemeans_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int]
_lib.softemeans_create.restype = _handle
_lib.softemeans_free.argtypes = [_handle]
_lib.softemeans_fit.argtypes = [_handle, _doubles, ctypes.c_int, ctypes.c_int]
_lib.softemeans_dim.argtypes = [_handle]
_lib.softemeans_dim.restype = ctypes.c_int
_lib.softemeans_epochs.argtypes = [_handle]
_lib.softemeans_epochs.restype = ctypes.c_int
_lib.softemeans_centroids.argtypes = [_handle, _doubles]
_lib.softemeans_initial_centroids.argtypes = [_handle, _doubles]
_lib.softemeans_training_mse.argtypes = [_handle, _doubles]
_lib.softemeans_info.argtypes = [_handle, ctypes.POINTER(ctypes.c_int), _doubles, _doubles, _doubles]


def _pointer(array):
    return array.ctypes.data_as(_doubles)


def squared_distances_to_nearest(X, centroids):
    """the index of each point's nearest centroid and its squared distance"""
    labels = np.empty(len(X), dtype=int)
    distances = np.empty(len(X))
    # in chunks, because all the point-centroid differences at once would not fit in memory
    for start in range(0, len(X), 1000):
        chunk = X[start:start + 1000]
        d = ((chunk[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels[start:start + 1000] = d.argmin(axis=1)
        distances[start:start + 1000] = d.min(axis=1)
    return labels, distances


class SoftEMeans(BaseEstimator):
    """e-means with a temperature. Tau_scale = 0 is the hard assignment case"""

    def __init__(self, k=256, T=10, tau_scale=0.0, seed=1, verbose=False):
        self.k = k
        self.T = T
        self.tau_scale = tau_scale
        self.seed = seed
        self.verbose = verbose

    def fit(self, X, y=None):
        X = check_array(X, dtype=np.float64, order="C")
        if not (isinstance(self.k, (int, np.integer)) and 1 <= self.k <= len(X)):
            raise ValueError(f"k must be a whole number from 1 to the number of points ({len(X)}), got {self.k}")
        if not (isinstance(self.T, (int, np.integer)) and self.T >= 1):
            raise ValueError(f"T must be a whole number of at least 1, got {self.T}")
        if self.tau_scale < 0:
            raise ValueError(f"tau_scale must be greater than or equal to 0, got {self.tau_scale}")

        handle = _lib.softemeans_create(self.k, self.T, self.tau_scale, self.seed, int(self.verbose))
        try:
            _lib.softemeans_fit(handle, _pointer(X), X.shape[0], X.shape[1])
            d = _lib.softemeans_dim(handle)
            self.centroids_ = np.empty((self.k, d))
            self.initial_centroids_ = np.empty((self.k, d))
            self.training_mse_ = np.empty(_lib.softemeans_epochs(handle))
            _lib.softemeans_centroids(handle, _pointer(self.centroids_))
            _lib.softemeans_initial_centroids(handle, _pointer(self.initial_centroids_))
            _lib.softemeans_training_mse(handle, _pointer(self.training_mse_))
            B, alpha0, tau, final_mse = ctypes.c_int(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            _lib.softemeans_info(handle, ctypes.byref(B), ctypes.byref(alpha0), ctypes.byref(tau),
                                 ctypes.byref(final_mse))
        finally:
            _lib.softemeans_free(handle)
        self.B_ = B.value
        self.alpha0_ = alpha0.value
        self.tau_ = tau.value
        self.final_training_mse_ = final_mse.value
        return self

    def _check_input(self, X):
        check_is_fitted(self, "centroids_")
        X = check_array(X, dtype=np.float64)
        if X.shape[1] != self.centroids_.shape[1]:
            raise ValueError(f"X has {X.shape[1]} columns but the model was fitted on {self.centroids_.shape[1]}")
        return X

    def predict(self, X):
        return squared_distances_to_nearest(self._check_input(X), self.centroids_)[0]

    def score(self, X, y=None):
        """negative MSE, because sklearn treats a higher score as better"""
        return -squared_distances_to_nearest(self._check_input(X), self.centroids_)[1].mean()
