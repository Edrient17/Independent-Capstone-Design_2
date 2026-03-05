#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>

struct Dataset {
    std::vector<std::vector<double>> X;
    std::vector<int> y;
    size_t n = 0, d = 0;
};

inline Dataset load_csv(const std::string& path) {
    std::ifstream fin(path);
    std::string line;
    std::vector<std::vector<double>> X;
    std::vector<int> y;

    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::vector<double> row;
        std::string cell;
        while (std::getline(ss, cell, ',')) {
            row.push_back(std::stod(cell));
        }
        int label = static_cast<int>(row.back());
        row.pop_back();
        X.push_back(row);
        y.push_back(label);
    }
    Dataset ds;
    ds.X = std::move(X);
    ds.y = std::move(y);
    ds.n = ds.X.size();
    ds.d = ds.X.empty() ? 0 : ds.X[0].size();
    return ds;
}
