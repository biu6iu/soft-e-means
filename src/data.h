#pragma once

#include <string>
#include <vector>

struct Matrix {
    int rows;
    int cols;
    std::vector<double> data;
};

Matrix read_csv(const std::string& path, int max_rows);
void write_csv(const std::string& path, const Matrix& m, const std::string& header);
