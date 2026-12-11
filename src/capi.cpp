// the C interface python calls through ctypes
#include "emeans.h"

#include <algorithm>

SoftEMeans* as_model(void* handle) {
    return static_cast<SoftEMeans*>(handle);
}
Matrix to_matrix(const double* x, int rows, int cols) {
    return Matrix{rows, cols, std::vector<double>(x, x + rows * cols)};
}

extern "C" {

void* softemeans_create(int k, int T, double tau_scale, int seed) {
    return new SoftEMeans(k, T, tau_scale, seed);
}

void softemeans_free(void* handle) {
    delete as_model(handle);
}

void softemeans_fit(void* handle, const double* x, int rows, int cols) {
    as_model(handle)->fit(to_matrix(x, rows, cols));
}

int softemeans_dim(void* handle) {
    return as_model(handle)->centroids.cols;
}

int softemeans_epochs(void* handle) {
    return as_model(handle)->T;
}

// out must have room for k x d values
void softemeans_centroids(void* handle, double* out) {
    const std::vector<double>& data = as_model(handle)->centroids.data;
    std::copy(data.begin(), data.end(), out);
}

// out must have room for k x d values
void softemeans_initial_centroids(void* handle, double* out) {
    const std::vector<double>& data = as_model(handle)->initial_centroids.data;
    std::copy(data.begin(), data.end(), out);
}

// out must have room for T values
void softemeans_training_mse(void* handle, double* out) {
    const std::vector<double>& history = as_model(handle)->training_mse;
    std::copy(history.begin(), history.end(), out);
}

// the results written through the pointers Python passes in
void softemeans_info(void* handle, int* B, double* alpha0, double* tau, double* final_training_mse) {
    SoftEMeans* model = as_model(handle);
    *B = model->B;
    *alpha0 = model->alpha0;
    *tau = model->tau;
    *final_training_mse = model->final_training_mse;
}

// out must have room for rows values
void softemeans_predict(void* handle, const double* x, int rows, int cols, int* out) {
    std::vector<int> labels = as_model(handle)->predict(to_matrix(x, rows, cols));
    std::copy(labels.begin(), labels.end(), out);
}

double softemeans_mse(void* handle, const double* x, int rows, int cols) {
    return as_model(handle)->mse(to_matrix(x, rows, cols));
}

}
