#pragma once

#include "data.h"

#include <random>
#include <vector>

class SoftEMeans {
public:
    SoftEMeans(int k, int T, double tau_scale, int seed);

    void fit(const Matrix& x);
    // index of the nearest centroid for each point
    std::vector<int> predict(const Matrix& x) const;  
    // mean squared distance to the nearest centroid
    double mse(const Matrix& x) const;                

    // settings
    const int k;
    const int T;
    const double tau_scale;

    Matrix centroids;  // k x d
    int B;
    double alpha0;
    double tau;

private:
    void initialise(const Matrix& x);
    void check_input(const Matrix& x) const;
    int nearest(const double* point, double& best_distance) const;

    std::vector<double> counts;  // N_j
    Matrix sums;                 // S_j, k x d
    std::mt19937_64 rng;
};
