#pragma once

#include <random>
#include <vector>

// a table of numbers stored row after row: element (i, j) is data[i * cols + j]
struct Matrix {
    int rows;
    int cols;
    std::vector<double> data;
};

class SoftEMeans {
public:
    SoftEMeans(int k, int T, double tau_scale, int seed, bool verbose);

    void fit(const Matrix& x);

    // settings
    const int k;
    const int T;
    const double tau_scale;
    // print progress during fit
    const bool verbose;

    // kept so other methods can start from the same points
    Matrix initial_centroids;  // k x d
    Matrix centroids;          // k x d
    int B;
    double alpha0;
    double tau;
    std::vector<double> training_mse;
    double final_training_mse;

private:
    void initialise(const Matrix& x);
    // mean squared distance to the nearest centroid
    double mse(const Matrix& x) const;
    // returns the nearest centroid's index and writes its squared distance into best_distance
    int nearest(const double* point, double& best_distance) const;
    // assign responsbilities for each point in terms of the centroids
    Matrix responsibilities(const Matrix& x, const std::vector<int>& batch) const;
    // the count and sum for every centroid, each point weighted by its responsibility
    void batch_stats(const Matrix& x, const std::vector<int>& batch, const Matrix& r,
                     std::vector<double>& n, Matrix& s) const;
    void ema_update(const std::vector<double>& n, const Matrix& s, double alpha);
    // use scaling laws to get batch size B and peak step alpha0 from k, n and T
    void set_scaling_laws(int n);
    // set scaling parameter for how evenly each point's weight is spread between centroids
    void set_temperature(const Matrix& x);
    // clusters whose count N_j has fallen below a tenth of the average count
    std::vector<int> dead_clusters() const;
    // splits a live donor into each dead cluster and returns how many were revived
    int revive();

    // cosine schedule. Falls from alpha0 at update t = 0 towards eps * alpha0 as t reaches M
    double step_size(int t, int M) const;

    std::vector<double> counts;  // N_j
    Matrix sums;                 // S_j, k x d
    std::mt19937_64 rng;
};
