#include "emeans.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>

double squared_distance(const double* a, const double* b, int d) {
    double total = 0.0;
    for (int j = 0; j < d; j++) {
        double diff = a[j] - b[j];
        total += diff * diff;
    }
    return total;
}

// constructor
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

// public methods
void SoftEMeans::fit(const Matrix& x) {
    initialise(x);
}

void SoftEMeans::initialise(const Matrix& x) {
    if (k > x.rows) {
        std::cerr << "cannot pick " << k << " distinct centroids from " << x.rows << " points\n";
        std::exit(1);
    }
    int d = x.cols;

    // shuffle every index and take the first k
    std::vector<int> order(x.rows);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);

    centroids = Matrix{k, d, std::vector<double>(k * d)};
    sums = Matrix{k, d, std::vector<double>(k * d)};
    // a near-zero count means the first batch's EMA update almost completely replaces the random start
    counts.assign(k, 1e-10);

    for (int j = 0; j < k; j++) {
        int i = order[j];
        for (int c = 0; c < d; c++) {
            centroids.data[j * d + c] = x.data[i * d + c];
            sums.data[j * d + c] = counts[j] * x.data[i * d + c];
        }
    }
}

std::vector<int> SoftEMeans::predict(const Matrix& x) const {
    check_input(x);
    std::vector<int> labels(x.rows);
    double best_distance;
    for (int i = 0; i < x.rows; i++) {
        labels[i] = nearest(&x.data[i * x.cols], best_distance);
    }
    return labels;
}

double SoftEMeans::mse(const Matrix& x) const {
    check_input(x);
    double total = 0.0;
    double best_distance;
    for (int i = 0; i < x.rows; i++) {
        nearest(&x.data[i * x.cols], best_distance);
        total += best_distance;
    }
    return total / x.rows;
}

// private methods
void SoftEMeans::initialise(const Matrix& x) {
    if (k > x.rows) {
        std::cerr << "cannot pick " << k << " distinct centroids from " << x.rows << " points\n";
        std::exit(1);
    }
    int d = x.cols;

    // shuffle every index and take the first k
    std::vector<int> order(x.rows);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);

    centroids = Matrix{k, d, std::vector<double>(k * d)};
    sums = Matrix{k, d, std::vector<double>(k * d)};
    // a near-zero count means the first batch's EMA update almost completely replaces the random start
    counts.assign(k, 1e-10);

    for (int j = 0; j < k; j++) {
        int i = order[j];
        for (int c = 0; c < d; c++) {
            centroids.data[j * d + c] = x.data[i * d + c];
            sums.data[j * d + c] = counts[j] * x.data[i * d + c];
        }
    }
}

void SoftEMeans::check_input(const Matrix& x) const {
    if (centroids.rows == 0) {
        std::cerr << "call fit before predict or mse\n";
        std::exit(1);
    }
    if (x.cols != centroids.cols) {
        std::cerr << "points have " << x.cols << " values but centroids have " << centroids.cols << "\n";
        std::exit(1);
    }
}

int SoftEMeans::nearest(const double* point, double& best_distance) const {
    int best = 0;
    best_distance = squared_distance(point, &centroids.data[0], centroids.cols);
    for (int j = 1; j < centroids.rows; j++) {
        double distance = squared_distance(point, &centroids.data[j * centroids.cols], centroids.cols);
        if (distance < best_distance) {
            best = j;
            best_distance = distance;
        }
    }
    return best;
}

Matrix SoftEMeans::responsibilities(const Matrix& x, const std::vector<int>& batch) const {
    int m = static_cast<int>(batch.size());

    // one row per point, and one col per centroid
    Matrix r{m, k, std::vector<double>(m * k, 0.0)};
    for (int b = 0; b < m; b++) {
        const double* point = &x.data[batch[b] * x.cols];
        if (tau == 0.0) {
            double best_distance;
            r.data[b * k + nearest(point, best_distance)] = 1.0;
        }
    }
    return r;
}

void SoftEMeans::batch_stats(const Matrix& x, const std::vector<int>& batch, const Matrix& r,
                             std::vector<double>& n, Matrix& s) const {
    int d = x.cols;
    n.assign(k, 0.0);
    s = Matrix{k, d, std::vector<double>(k * d, 0.0)};
    for (int b = 0; b < r.rows; b++) {
        const double* point = &x.data[batch[b] * d];
        for (int j = 0; j < k; j++) {
            double weight = r.data[b * k + j];
            n[j] += weight;
            for (int c = 0; c < d; c++) {
                s.data[j * d + c] += weight * point[c];
            }
        }
    }
}

void SoftEMeans::ema_update(const std::vector<double>& n, const Matrix& s, double alpha) {
    int d = centroids.cols;
    for (int j = 0; j < k; j++) {
        counts[j] = (1.0 - alpha) * counts[j] + alpha * n[j];
        for (int c = 0; c < d; c++) {
            sums.data[j * d + c] = (1.0 - alpha) * sums.data[j * d + c] + alpha * s.data[j * d + c];
        }
        // prevent division by zero, so just keep old centroid
        if (counts[j] == 0.0) {
            continue;
        }
        for (int c = 0; c < d; c++) {
            centroids.data[j * d + c] = sums.data[j * d + c] / counts[j];
        }
    }
}
