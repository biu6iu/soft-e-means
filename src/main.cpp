#include "data.h"
#include "emeans.h"

#include <cstdlib>
#include <iostream>

int main(int argc, char* argv[]) {
    if (argc != 4) {
        std::cerr << "usage: train <tau_scale> <T> <seed>\n";
        return 1;
    }
    double tau_scale = std::atof(argv[1]);
    int T = std::atoi(argv[2]);
    int seed = std::atoi(argv[3]);
    if (T < 1) {
        std::cerr << "T must be at least 1, got " << argv[2] << "\n";
        return 1;
    }
    const int k = 256;

    Matrix train = read_csv("data/sift_train.csv", -1);
    std::cout << "train: " << train.rows << " x " << train.cols << "\n";

    SoftEMeans model(k, T, tau_scale, seed);
    model.fit(train);

    return 0;
}
