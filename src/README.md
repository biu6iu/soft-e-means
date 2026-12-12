# src

the e-means algorithm plus a small layer so Python can call it.

## `emeans.h` and `emeans.cpp`

`Matrix` stores a table of numbers as `rows`, `cols` and one flat `std::vector<double>` row-major order so element `(i, j)` is `data[i * cols + j]`.

`SoftEMeans` takes its settings in the constructor: the number of clusters `k`, the epoch budget `T`, the temperature scale `tau_scale`, and a random seed.

- `fit(x)` runs the algorithm:
  1. picks `k` random training points as the starting centroids.
  2. sets the temperature from the data.
  3. gets the batch size `B` and peak step size `alpha0` from the paper's scaling laws.
  4. for each epoch, shuffles the data and, for each batch, computes the responsibilities, then updates the running counts and sums with an EMA whose step size follows a cosine curve.
  5. finishes by setting each centroid to the average of what it was given in the last epoch.
- `predict(x)` gives each point's nearest centroid.
- `mse(x)` gives the mean squared distance to the nearest centroid.


## `capi.cpp`

Python cannot call a C++ class directly, so these `extern "C"` functions wrap it in plain C types - create a model, fit it on a pointer to numpy's data, copy the results out, and free it. Each one just forwards to the class. Built into `build/libsoftemeans.dylib` by `make lib`.
