#include "emeans.h"

#include <algorithm>
#include <cmath>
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
SoftEMeans::SoftEMeans(int k, int T, double tau_scale, int seed, bool verbose)
    : k(k),
      T(T),
      tau_scale(tau_scale),
      verbose(verbose),
      initial_centroids{0, 0, {}},
      centroids{0, 0, {}},
      B(0),
      alpha0(0.0),
      tau(0.0),
      final_training_mse(0.0),
      sums{0, 0, {}},
      rng(seed) {}

// public methods
void SoftEMeans::fit(const Matrix& x) {
    training_mse.clear();
    initialise(x);
    set_temperature(x);
    set_scaling_laws(x.rows);

    int n = x.rows;
    int batches = n / B; 
    int M = T * batches;
    if (verbose) {
        std::cout << "tau = " << tau << ", B = " << B << ", alpha0 = " << alpha0 << ", " << batches << " updates per epoch\n";
    }

    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::vector<double> batch_counts;
    Matrix batch_sums{0, 0, {}};
    int t = 0;

    // plain (unweighted) totals over the final epoch, for the last-epoch mean
    int d = x.cols;
    std::vector<double> last_counts(k, 0.0);
    Matrix last_sums{k, d, std::vector<double>(k * d, 0.0)};

    for (int epoch = 0; epoch < T; epoch++) {
        int revivals = 0;
        std::shuffle(order.begin(), order.end(), rng);
        for (int b = 0; b < batches; b++) {
            std::vector<int> batch(order.begin() + b * B, order.begin() + (b + 1) * B);
            Matrix r = responsibilities(x, batch);
            batch_stats(x, batch, r, batch_counts, batch_sums);
            if (epoch == T - 1) {
                for (int j = 0; j < k; j++) {
                    last_counts[j] += batch_counts[j];
                    for (int c = 0; c < d; c++) {
                        last_sums.data[j * d + c] += batch_sums.data[j * d + c];
                    }
                }
            }
            ema_update(batch_counts, batch_sums, step_size(t, M));
            t++;
            if (t % 5 == 0) {
                revivals += revive();
            }
        }
        training_mse.push_back(mse(x));
        if (verbose) {
            std::cout << "epoch " << epoch + 1 << "/" << T << ": training MSE " << training_mse.back()
                      << ", revivals " << revivals << "\n";
        }
    }

    // each centroid becomes the average of what it was given in the final epoch
    for (int j = 0; j < k; j++) {
        // a centroid that got nothing in the final epoch keeps S_j / N_j
        if (last_counts[j] == 0.0) {
            continue;
        }
        for (int c = 0; c < d; c++) {
            centroids.data[j * d + c] = last_sums.data[j * d + c] / last_counts[j];
        }
    }
    final_training_mse = mse(x);
    if (verbose) {
        std::cout << "last-epoch mean: training MSE " << final_training_mse << "\n";
    }
}

// private methods
double SoftEMeans::mse(const Matrix& x) const {
    double total = 0.0;
    double best_distance;
    for (int i = 0; i < x.rows; i++) {
        nearest(&x.data[i * x.cols], best_distance);
        total += best_distance;
    }
    return total / x.rows;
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
    initial_centroids = centroids;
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
        // hard assignment case
        if (tau == 0.0) {
            double best_distance;
            r.data[b * k + nearest(point, best_distance)] = 1.0;
        } else {
            double* row = &r.data[b * k];
            double min_distance = 0.0;

            // find row minimum
            for (int j = 0; j < k; j++) {
                row[j] = squared_distance(point, &centroids.data[j * x.cols], x.cols);
                if (j == 0 || row[j] < min_distance) {
                    min_distance = row[j];
                }
            }

            // subtracting the row minimum gives the nearest centroid exp(0) = 1, so the total is never 0
            double total = 0.0;
            for (int j = 0; j < k; j++) {
                row[j] = std::exp(-(row[j] - min_distance) / tau);
                total += row[j];
            }
            for (int j = 0; j < k; j++) {
                row[j] /= total;
            }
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

void SoftEMeans::set_scaling_laws(int n) {
    double raw_B = 0.035 * std::pow(k, 0.13) * std::pow(n, 0.88) * std::pow(T, 0.81);
    B = static_cast<int>(std::pow(2.0, std::round(std::log2(raw_B))));
    B = std::max(1, std::min(B, n));  // tiny datasets could otherwise round B down to 0

    alpha0 = 0.824 * std::pow(k, -0.46) * std::pow(B, 0.90) * std::pow(n, -0.45) * std::pow(T, -0.11);
    alpha0 = std::min(alpha0, 1.0);
}

double SoftEMeans::step_size(int t, int M) const {
    const double eps = 0.1;

     // standard C++17 has no pi constant
    const double pi = std::acos(-1.0);
    double cosine = 0.5 * (1.0 + std::cos(pi * t / M));
    return alpha0 * (eps + (1.0 - eps) * cosine);
}

std::vector<int> SoftEMeans::dead_clusters() const {
    double average = std::accumulate(counts.begin(), counts.end(), 0.0) / k;
    std::vector<int> dead;
    for (int j = 0; j < k; j++) {
        if (counts[j] < 0.1 * average) {
            dead.push_back(j);
        }
    }
    return dead;
}

int SoftEMeans::revive() {
    std::vector<int> dead = dead_clusters();
    // a dead cluster can never be picked as a donor
    std::vector<double> weights = counts;
    for (int j : dead) {
        weights[j] = 0.0;
    }
    const double delta = 1.0 / 128.0;
    int d = centroids.cols;
    int revived = 0;
    for (int target : dead) {
        // if more dead clusters than live donors, the rest stay dead until the next check
        if (std::accumulate(weights.begin(), weights.end(), 0.0) == 0.0) {
            break;
        }
        std::discrete_distribution<int> pick(weights.begin(), weights.end());
        int donor = pick(rng);
        weights[donor] = 0.0;

        counts[donor] /= 2.0;
        counts[target] = counts[donor];
        for (int c = 0; c < d; c++) {
            double value = centroids.data[donor * d + c];
            // opposite nudges on alternate coordinates, so the two copies start apart
            double nudge = (c % 2 == 0) ? delta : -delta;
            centroids.data[target * d + c] = value * (1.0 + nudge);
            centroids.data[donor * d + c] = value * (1.0 - nudge);
            sums.data[target * d + c] = counts[target] * centroids.data[target * d + c];
            sums.data[donor * d + c] = counts[donor] * centroids.data[donor * d + c];
        }
        revived++;
    }
    return revived;
}

void SoftEMeans::set_temperature(const Matrix& x) {
    if (tau_scale < 0.0) {
        std::cerr << "tau_scale must be greater than or equal to 0, got " << tau_scale << "\n";
        std::exit(1);
    }
    // hard e-means case
    if (tau_scale == 0.0) {
        tau = 0.0;
        return;
    }

    std::vector<double> distances(x.rows);
    for (int i = 0; i < x.rows; i++) {
        nearest(&x.data[i * x.cols], distances[i]);
    }
    std::sort(distances.begin(), distances.end());
    int n = x.rows;

    // get median squared distance
    double m0;
    if (n % 2 == 1) {
        m0 = distances[n / 2];
    } else {
        m0 = 0.5 * (distances[n / 2 - 1] + distances[n / 2]);
    }
    tau = tau_scale * m0;
}
