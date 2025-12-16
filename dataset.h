#ifndef DATASET_H
#define DATASET_H

#include <vector>
#include <string>
#include <tuple>

struct MatrixData {
    std::vector<float> features;
    std::vector<int> labels;
    int rows;
    int cols;
};

class DataLoader {
public:

    static MatrixData loadCSV(const std::string& filename, int labelColIdx = -1);
    
    static std::pair<MatrixData, MatrixData> split(const MatrixData& data, float testSizeRatio);
};

#endif