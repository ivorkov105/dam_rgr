#include <iostream>
#include <chrono>
#include <vector>
#include <iomanip>
#include <cmath>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include "dataset.h"
#include "knn.h"

float calculateAccuracy(const std::vector<int>& neighborIndices,
                        const std::vector<int>& trainLabels,
                        const std::vector<int>& testLabels,
                        int numTest,
                        int k)
{
    int correct = 0;
    for (int i = 0; i < numTest; ++i) {
        std::vector<int> classCounts(100, 0);
        for (int n = 0; n < k; ++n) {
            int neighborIdx = neighborIndices[i * k + n];
            int label = trainLabels[neighborIdx];
            if(label >= 0 && label < 100) classCounts[label]++;
        }

        int predictedClass = -1;
        int maxVotes = -1;
        for(int c = 0; c < 100; ++c) {
            if(classCounts[c] > maxVotes) {
                maxVotes = classCounts[c];
                predictedClass = c;
            }
        }

        if (predictedClass == testLabels[i]) {
            correct++;
        }
    }
    return (float)correct / numTest * 100.0f;
}

void saveResults(const std::string& inputCsvPath, 
                 const std::vector<int>& testLabels, 
                 const std::vector<int>& neighborIndices,
                 const std::vector<int>& trainLabels,
                 int numTest, 
                 int k, 
                 double cpuTime, 
                 double gpuTime) 
{
    std::string dir = "";
    std::string fileName = inputCsvPath;
    
    size_t lastSlash = inputCsvPath.find_last_of("/\\");
    if (lastSlash != std::string::npos) {
        dir = inputCsvPath.substr(0, lastSlash);
        fileName = inputCsvPath.substr(lastSlash + 1);
    }
    
    std::string outputFilename = dir + "/preds/results_" + fileName;
    
    std::ofstream outFile(outputFilename);

    if (!outFile.is_open()) {
        std::cerr << "Error: Could not create output file at " << outputFilename << std::endl;
        std::cerr << "Make sure the 'preds' directory exists inside 'datasets'!" << std::endl;
        return;
    }

    std::string datasetName = fileName;
    size_t lastDot = datasetName.find_last_of(".");
    if (lastDot != std::string::npos) datasetName = datasetName.substr(0, lastDot);

    outFile << "Metadata,CPU_Time," << cpuTime << ",GPU_Time," << gpuTime << ",Dataset," << datasetName << "\n";

    outFile << "TrueLabel,PredictedLabel\n";

    for (int i = 0; i < numTest; ++i) {
        std::vector<int> classCounts(100, 0);
        
        for (int n = 0; n < k; ++n) {
            int neighborIdx = neighborIndices[i * k + n];
            int label = trainLabels[neighborIdx];
            if (label >= 0 && label < 100) classCounts[label]++;
        }

        int predictedClass = -1;
        int maxVotes = -1;
        for (int c = 0; c < 100; ++c) {
            if (classCounts[c] > maxVotes) {
                maxVotes = classCounts[c];
                predictedClass = c;
            }
        }
        
        outFile << testLabels[i] << "," << predictedClass << "\n";
    }

    std::cout << ">>> Results saved to: " << outputFilename << std::endl;
    outFile.close();
}

int main() {
    std::string csvPath1 = "C:/Users/ivork/VSCodeProjects/dam_rgr/datasets/fashion-mnist_train.csv"; 
    std::string csvPath2 = "C:/Users/ivork/VSCodeProjects/dam_rgr/datasets/covtype_prepared.csv";
    std::string csvPath3 = "C:/Users/ivork/VSCodeProjects/dam_rgr/datasets/fashion-mnist_test.csv";
    
    int labelCol = 0; 
    float testRatio = 0.2f;
    int k = 10;

    std::string csvPath = csvPath3;

    std::cout << "Loaded dataset: " << csvPath << std::endl;
    std::cout << "k = " << k << std::endl;
    MatrixData data = DataLoader::loadCSV(csvPath, labelCol);
    if (data.rows == 0) {
        std::cerr << "Error: No data loaded." << std::endl;
        return 1;
    }
    std::cout << "Total rows: " << data.rows << ", Features: " << data.cols << std::endl;

    auto splitData = DataLoader::split(data, testRatio);
    MatrixData train = splitData.first;
    MatrixData test = splitData.second;

    std::cout << "Train rows: " << train.rows << std::endl;
    std::cout << "Test rows:  " << test.rows << std::endl;

    auto startCpu = std::chrono::high_resolution_clock::now();
    KnnResult resCpu = knn_cpu(train.features, test.features, train.rows, test.rows, train.cols, k);
    auto endCpu = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diffCpu = endCpu - startCpu;
    
    float accCpu = calculateAccuracy(resCpu.neighborIndices, train.labels, test.labels, test.rows, k);
    std::cout << "CPU Time: " << diffCpu.count() << " s | Accuracy: " << accCpu << "%" << std::endl;

    cudaFree(0);

    auto startGpu = std::chrono::high_resolution_clock::now();
    KnnResult resGpu = knn_cuda(train.features, test.features, train.rows, test.rows, train.cols, k);
    auto endGpu = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diffGpu = endGpu - startGpu;

    float accGpu = calculateAccuracy(resGpu.neighborIndices, train.labels, test.labels, test.rows, k);
    std::cout << "GPU Time: " << diffGpu.count() << " s | Accuracy: " << accGpu << "%" << std::endl;

    double speedup = diffCpu.count() / diffGpu.count();
    std::cout << "Speedup: " << speedup << "x" << std::endl;

    for(int i=0; i<5; ++i) {
        std::cout << "Test[" << i << "]: CPU idx=" << resCpu.neighborIndices[i*k] 
                  << " | GPU idx=" << resGpu.neighborIndices[i*k] << std::endl;
    }

    saveResults(csvPath, test.labels, resGpu.neighborIndices, train.labels, test.rows, k, diffCpu.count(), diffGpu.count());

    return 0;
}