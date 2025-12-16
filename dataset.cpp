#include "dataset.h"
#include "csv.hpp"
#include <random>
#include <algorithm>
#include <iostream>
#include <vector>
#include <numeric>

using namespace csv;

MatrixData DataLoader::loadCSV(const std::string& filename, int labelColIdx) {
    MatrixData result;
    
    CSVFormat format;
    format.delimiter(',');
    CSVReader reader(filename, format);

    auto colNames = reader.get_col_names();
    int totalCols = colNames.size();
    
    if (labelColIdx < 0) {
        labelColIdx = totalCols + labelColIdx; 
    }

    result.cols = totalCols - 1; 
    result.rows = 0;

    for (CSVRow& row : reader) {
        result.rows++;
        
        for (int i = 0; i < totalCols; ++i) {
            if (i == labelColIdx) {
                if (row[i].is_int()) {
                    result.labels.push_back(row[i].get<int>());
                } else {
                    result.labels.push_back(static_cast<int>(row[i].get<float>()));
                }
            } 
            else {
                result.features.push_back(row[i].get<float>());
            }
        }
    }
    
    return result;
}

std::pair<MatrixData, MatrixData> DataLoader::split(const MatrixData& data, float testSizeRatio) {
    std::vector<int> indices(data.rows);
    std::iota(indices.begin(), indices.end(), 0);
    
    std::mt19937 g(42); 
    std::shuffle(indices.begin(), indices.end(), g);

    int testCount = static_cast<int>(data.rows * testSizeRatio);
    int trainCount = data.rows - testCount;

    MatrixData train, test;
    train.rows = trainCount;
    train.cols = data.cols;
    test.rows = testCount;
    test.cols = data.cols;

    train.features.reserve(trainCount * data.cols);
    train.labels.reserve(trainCount);
    test.features.reserve(testCount * data.cols);
    test.labels.reserve(testCount);

    for (int i = 0; i < data.rows; ++i) {
        int idx = indices[i];
        MatrixData* target = (i < testCount) ? &test : &train;

        target->labels.push_back(data.labels[idx]);
        
        int startFeature = idx * data.cols;
        for (int c = 0; c < data.cols; ++c) {
            target->features.push_back(data.features[startFeature + c]);
        }
    }

    return {train, test};
}