cmake_minimum_required(VERSION 3.18)
project(myTorch LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

include_directories(include)

# Source files
set(SOURCES
    src/tensor.cpp
    src/layers.cpp
    src/ops_cpu.cpp
    src/ops_cuda.cu
)

# Create library
add_library(mytorch ${SOURCES})

# Example executable
add_executable(train_spiral examples/main.cpp)
target_link_libraries(train_spiral mytorch)
