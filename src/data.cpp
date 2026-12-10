#include "data.h"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

Matrix read_csv(const std::string& path, int max_rows) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "cannot open " << path << "\n";
        std::exit(1);
    }

    Matrix m{0, 0, {}};
    std::string line;
    std::string cell;
    while ((max_rows < 0 || m.rows < max_rows) && std::getline(file, line)) {
        std::stringstream ss(line);
        int count = 0;
        while (std::getline(ss, cell, ',')) {
            m.data.push_back(std::stod(cell));
            count++;
        }

        if (m.rows == 0) {
            m.cols = count;
        } else if (count != m.cols) {
            std::cerr << path << ": row " << m.rows + 1 << " has " << count
                      << " values, expected " << m.cols << "\n";
            std::exit(1);
        }
        m.rows++;
    }
    return m;
}

void write_csv(const std::string& path, const Matrix& m, const std::string& header) {
    std::ofstream file(path);
    if (!file) {
        std::cerr << "cannot write " << path << "\n";
        std::exit(1);
    }
    file << header;
    // 17 significant digits write every double exactly so the files reload with no rounding
    file << std::setprecision(17);
    for (int i = 0; i < m.rows; i++) {
        for (int j = 0; j < m.cols; j++) {
            if (j > 0) {
                file << ",";
            }
            file << m.data[i * m.cols + j];
        }
        file << "\n";
    }
}
