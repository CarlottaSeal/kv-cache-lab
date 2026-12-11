cmake_minimum_required(VERSION 3.18)
project(kv-cache-lab LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CUDA_ARCH "120" CACHE STRING "CUDA SM architecture")
set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH})
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math -lineinfo")

include_directories(${PROJECT_SOURCE_DIR}/include)

add_executable(read_bw bench/read_bw.cu)
