#include "emeans.h"

// A free function rather than a member: it only needs the two rows, not the model's state.
double squared_distance(const double* a, const double* b, int d) {
    double total = 0.0;
    for (int j = 0; j < d; j++) {
        double diff = a[j] - b[j];
        total += diff * diff;
    }
    return total;
}

SoftEMeans::SoftEMeans(int k, int T, double tau_scale, int seed)
    : k(k),
      T(T),
      tau_scale(tau_scale),
      centroids{0, 0, {}},
      B(0),
      alpha0(0.0),
      tau(0.0),
      sums{0, 0, {}},
      rng(seed) {}

void SoftEMeans::fit(const Matrix& x) {
    (void)x;  // silences the unused-parameter warning until the training steps are written
}
