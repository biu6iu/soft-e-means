#include "data.h"
#include "emeans.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char* argv[]) {
    if (argc < 4 || argc > 5) {
        std::cerr << "usage: train <tau_scale> <T> <seed> [max_rows]\n";
        return 1;
    }
    double tau_scale = std::atof(argv[1]);
    int T = std::atoi(argv[2]);
    int seed = std::atoi(argv[3]);
    int max_rows = -1;
    if (argc == 5) {
        max_rows = std::atoi(argv[4]);
    }
    if (T < 1) {
        std::cerr << "T must be at least 1, got " << argv[2] << "\n";
        return 1;
    }
    const int k = 256;

    Matrix train = read_csv("data/sift_train.csv", max_rows);
    std::cout << "train: " << train.rows << " x " << train.cols << "\n";

    SoftEMeans model(k, T, tau_scale, seed);
    model.fit(train);

    std::string method = "hard";
    if (tau_scale > 0.0) {
        method = "soft";
    }
    std::ostringstream header;
    header << "# method=" << method << "\n"
           << "# seed=" << seed << "\n"
           << "# T=" << T << "\n"
           << "# k=" << k << "\n"
           << "# n=" << train.rows << "\n"
           << "# B=" << model.B << "\n"
           << "# alpha0=" << model.alpha0 << "\n"
           << "# tau_scale=" << tau_scale << "\n";

    std::string folder = "results/centroids/";
    std::filesystem::create_directories(folder);
    
    // the starting points depend only on the seed and the data, so every method and T shares this file
    write_csv(folder + "init_seed" + std::to_string(seed) + ".csv", model.initial_centroids,
              "# seed=" + std::to_string(seed) + "\n# n=" + std::to_string(train.rows) + "\n");
    std::string path = folder + method + "_T" + std::to_string(T) + "_seed" + std::to_string(seed) + ".csv";
    write_csv(path, model.centroids, header.str());
    std::cout << "wrote " << path << "\n";
    return 0;
}
