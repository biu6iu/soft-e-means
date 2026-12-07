#pragma once

#include "data.h"

#include <random>
#include <vector>

class SoftEMeans {
public:
    SoftEMeans(int k, int T, double tau_scale, int seed);

    void fit(const Matrix& x);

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

    std::vector<double> counts;  // N_j
    Matrix sums;                 // S_j, k x d
    std::mt19937_64 rng;
};
