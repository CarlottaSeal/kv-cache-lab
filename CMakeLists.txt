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

add_library(attn STATIC src/attn.cu)

add_executable(test_attn tests/test_attn.cu)
target_link_libraries(test_attn attn)

add_executable(bench_attn bench/bench_attn.cu)
target_link_libraries(bench_attn attn)

add_executable(quant_dump tests/quant_dump.cu)
target_link_libraries(quant_dump attn)
