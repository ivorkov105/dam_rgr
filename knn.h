#ifndef KNN_H
#define KNN_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <numeric>

struct KnnResult {
    std::vector<int> neighborIndices;
    std::vector<float> distances;
};

KnnResult knn_cpu(
    const std::vector<float>& trainData,
    const std::vector<float>& testData,
    int numTrain,
    int numTest,
    int inputDim,
    int k
);

KnnResult knn_cuda(
    const std::vector<float>& trainData,
    const std::vector<float>& testData,
    int numTrain,
    int numTest,
    int inputDim,
    int k
);

#endif