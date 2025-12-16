#include "knn.h"

struct Neighbor {
    int index;
    float dist;
    
    bool operator<(const Neighbor& other) const {
        return dist < other.dist;
    }
};

KnnResult knn_cpu(
    const std::vector<float>& trainData,
    const std::vector<float>& testData,
    int numTrain,
    int numTest,
    int inputDim,
    int k
) {
    KnnResult result;
    result.neighborIndices.resize(numTest * k);
    result.distances.resize(numTest * k);

    for (int i = 0; i < numTest; ++i) {
        std::vector<Neighbor> candidates;
        candidates.reserve(numTrain);

        for (int j = 0; j < numTrain; ++j) {
            float dist = 0.0f;
            for (int d = 0; d < inputDim; ++d) {
                float diff = testData[i * inputDim + d] - trainData[j * inputDim + d];
                dist += diff * diff;
            }
            candidates.push_back({j, std::sqrt(dist)});
        }

        std::partial_sort(
            candidates.begin(), 
            candidates.begin() + k, 
            candidates.end()
        );

        for (int n = 0; n < k; ++n) {
            result.neighborIndices[i * k + n] = candidates[n].index;
            result.distances[i * k + n] = candidates[n].dist;
        }
    }

    return result;
}