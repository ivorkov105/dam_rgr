cmake_minimum_required(VERSION 3.12)

project(DAM_RGR LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

include_directories(${CMAKE_SOURCE_DIR})

add_executable(dam_rgr 
    main.cpp
    dataset.cpp
    knn.cpp
    knn_cuda.cu
)

set(CMAKE_CUDA_ARCHITECTURES "75")

set_property(TARGET dam_rgr PROPERTY CUDA_RUNTIME_LIBRARY Static)

if(MSVC)
    set_property(TARGET dam_rgr PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()