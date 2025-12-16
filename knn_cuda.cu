#include "knn.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>
#include <algorithm>

#define cudaCheckError(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
   if (code != cudaSuccess) {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

__global__ void compute_distances_kernel(
    const float* __restrict__ trainData,
    const float* __restrict__ testData,
    float* __restrict__ distMatrix,
    int numTrain,
    int numTest,
    int dim,
    int testOffset
) {
    int trainIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int testIdx = blockIdx.y * blockDim.y + threadIdx.y;

    if (trainIdx >= numTrain || testIdx >= numTest) return;

    float dist = 0.0f;
    
    int trainPtr = trainIdx * dim;
    int testPtr  = testIdx * dim;

    for (int d = 0; d < dim; ++d) {
        float diff = testData[testPtr + d] - trainData[trainPtr + d];
        dist += diff * diff;
    }

    distMatrix[testIdx * numTrain + trainIdx] = sqrtf(dist);
}

KnnResult knn_cuda(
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

    float *d_train;
    cudaCheckError(cudaMalloc(&d_train, numTrain * inputDim * sizeof(float)));
    cudaCheckError(cudaMemcpy(d_train, trainData.data(), numTrain * inputDim * sizeof(float), cudaMemcpyHostToDevice));

    dim3 blockSize(16, 16); 

    const int TEST_BATCH_SIZE = 1000; 

    float *d_test, *d_dists;
    cudaCheckError(cudaMalloc(&d_test, TEST_BATCH_SIZE * inputDim * sizeof(float)));
    cudaCheckError(cudaMalloc(&d_dists, TEST_BATCH_SIZE * numTrain * sizeof(float)));

    std::vector<float> h_dists_batch(TEST_BATCH_SIZE * numTrain);

    struct Element {
        int index;
        float dist;
        bool operator<(const Element& other) const { return dist < other.dist; }
    };
    std::vector<Element> row_candidates(numTrain);

    for (int i = 0; i < numTest; i += TEST_BATCH_SIZE) {
        int currentBatchSize = std::min(TEST_BATCH_SIZE, numTest - i);

        cudaCheckError(cudaMemcpy(d_test, 
                                  testData.data() + i * inputDim, 
                                  currentBatchSize * inputDim * sizeof(float), 
                                  cudaMemcpyHostToDevice));

        dim3 gridSize(
            (numTrain + blockSize.x - 1) / blockSize.x,
            (currentBatchSize + blockSize.y - 1) / blockSize.y
        );

        compute_distances_kernel<<<gridSize, blockSize>>>(
            d_train, d_test, d_dists, 
            numTrain, currentBatchSize, inputDim, i
        );
        cudaCheckError(cudaPeekAtLastError());
        cudaCheckError(cudaDeviceSynchronize());

        cudaCheckError(cudaMemcpy(h_dists_batch.data(), 
                                  d_dists, 
                                  currentBatchSize * numTrain * sizeof(float), 
                                  cudaMemcpyDeviceToHost));
        
        #pragma omp parallel for
        for (int localIdx = 0; localIdx < currentBatchSize; ++localIdx) {
            int globalTestIdx = i + localIdx;

            std::vector<Element> local_candidates(numTrain);

            for (int j = 0; j < numTrain; ++j) {
                local_candidates[j] = { j, h_dists_batch[localIdx * numTrain + j] };
            }

            std::partial_sort(
                local_candidates.begin(), 
                local_candidates.begin() + k, 
                local_candidates.end()
            );

            for (int n = 0; n < k; ++n) {
                result.neighborIndices[globalTestIdx * k + n] = local_candidates[n].index;
                result.distances[globalTestIdx * k + n] = local_candidates[n].dist;
            }
        }
    }

    cudaFree(d_train);
    cudaFree(d_test);
    cudaFree(d_dists);

    return result;
}