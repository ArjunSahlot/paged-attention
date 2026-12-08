cmake_minimum_required(VERSION 3.24)

include(cmake/ConfigureCUDA.cmake)

project(paged_attention LANGUAGES CXX CUDA)

find_package(OpenSSL REQUIRED COMPONENTS Crypto)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES native)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion")

add_library(prefix_hash STATIC src/prefix_hash.cpp)
target_include_directories(prefix_hash PUBLIC src)
target_link_libraries(prefix_hash PUBLIC OpenSSL::Crypto)

add_executable(test_prefix_hash tests/test_prefix_hash.cpp)
target_link_libraries(test_prefix_hash PRIVATE prefix_hash)

# Test for the CPU reference attention
add_executable(test_attention_cpu tests/test_attention_cpu.cpp src/attention_cpu.cpp)
target_include_directories(test_attention_cpu PRIVATE src)

# Test for KV-cache block allocation
add_executable(test_block_manager tests/test_block_manager.cpp src/block_manager.cpp)
target_include_directories(test_block_manager PRIVATE src)
target_link_libraries(test_block_manager PRIVATE prefix_hash)

# Tests for contiguous GPU attention and paged KV-cache writes
add_executable(test_attention_gpu
    tests/test_attention_gpu.cu
    src/attention_gpu.cu
    src/attention_cpu.cpp
    src/paged_attention.cu)
target_include_directories(test_attention_gpu PRIVATE src)

# Times the contiguous kernel against the paged kernel, prints csv
add_executable(bench_attention bench/bench_attention.cu src/attention_gpu.cu src/paged_attention.cu src/attention_cpu.cpp)
target_include_directories(bench_attention PRIVATE src)

# Simulates a server with fake requests: how many fit at once with each block size, prints csv
add_executable(bench_memory bench/bench_memory.cpp src/block_manager.cpp)
target_include_directories(bench_memory PRIVATE src)
target_link_libraries(bench_memory PRIVATE prefix_hash)

add_executable(bench_prefix_cache bench/bench_prefix_cache.cu src/block_manager.cpp src/paged_attention.cu)
target_include_directories(bench_prefix_cache PRIVATE src)
target_link_libraries(bench_prefix_cache PRIVATE prefix_hash)

option(PAGED_ATTENTION_BUILD_QWEN_REPLAY "Build the shared library for the Qwen replay benchmark" OFF)
if(PAGED_ATTENTION_BUILD_QWEN_REPLAY)
    set_target_properties(prefix_hash PROPERTIES POSITION_INDEPENDENT_CODE ON)
    add_library(qwen_replay SHARED
        bench/qwen/decode_request.cpp
        bench/qwen/replay_bridge.cu
        src/attention_gpu.cu
        src/block_manager.cpp
        src/paged_attention.cu)
    target_include_directories(qwen_replay PRIVATE src)
    target_compile_features(qwen_replay PRIVATE cuda_std_17)
    target_link_libraries(qwen_replay PRIVATE prefix_hash)
endif()

# Test for the paged kernels (write + attention), checked against the CPU one
add_executable(test_paged_attention tests/test_paged_attention.cu src/paged_attention.cu src/attention_cpu.cpp src/block_manager.cpp)
target_include_directories(test_paged_attention PRIVATE src)
target_link_libraries(test_paged_attention PRIVATE prefix_hash)
