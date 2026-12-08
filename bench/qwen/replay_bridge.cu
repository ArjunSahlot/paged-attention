#include "attention_gpu.hpp"
#include "paged_attention.hpp"

#include <cuda_runtime.h>

// This layout is shared with the Python ctypes binding. All tensor pointers refer to CUDA memory.
struct QwenReplayAttention {
    const float *query;
    const float *keys;
    const float *values;
    const int *sequence_lengths;
    const int *block_tables; // Null selects the contiguous cache.
    float *output;
    int batch_size;
    int max_sequence_length;
    int block_size;
    int num_heads;
    int head_dim;
};

namespace {

struct CudaEvent {
    cudaEvent_t handle = nullptr;

    CudaEvent() = default;
    CudaEvent(const CudaEvent &) = delete;
    CudaEvent &operator=(const CudaEvent &) = delete;

    ~CudaEvent() {
        if (handle != nullptr) {
            cudaEventDestroy(handle);
        }
    }
};

bool valid_attention(const QwenReplayAttention &input) {
    return input.query && input.keys && input.values && input.sequence_lengths && input.output &&
           input.batch_size > 0 && input.max_sequence_length > 0 && input.num_heads > 0 && input.head_dim > 0 &&
           (input.block_tables == nullptr || input.block_size > 0);
}

cudaError_t enqueue_attention(const QwenReplayAttention &input, int launches) {
    if (input.block_tables == nullptr) {
        for (int launch = 0; launch < launches; ++launch) {
            attention_gpu(input.query, input.keys, input.values, input.sequence_lengths, input.output, input.batch_size,
                          input.max_sequence_length, input.num_heads, input.head_dim);
        }
    } else {
        const int table_stride = 1 + (input.max_sequence_length - 1) / input.block_size;
        for (int launch = 0; launch < launches; ++launch) {
            paged_attention_gpu(input.query, input.keys, input.values, input.block_tables, input.sequence_lengths,
                                input.output, input.batch_size, table_stride, input.block_size, input.num_heads,
                                input.head_dim);
        }
    }
    return cudaGetLastError();
}

cudaError_t measure_attention(const QwenReplayAttention &input, int launches, float &milliseconds_per_launch) {
    CudaEvent start;
    CudaEvent stop;
    if (const auto status = cudaEventCreate(&start.handle); status != cudaSuccess) {
        return status;
    }
    if (const auto status = cudaEventCreate(&stop.handle); status != cudaSuccess) {
        return status;
    }
    if (const auto status = cudaEventRecord(start.handle); status != cudaSuccess) {
        return status;
    }
    if (const auto status = enqueue_attention(input, launches); status != cudaSuccess) {
        return status;
    }
    if (const auto status = cudaEventRecord(stop.handle); status != cudaSuccess) {
        return status;
    }
    if (const auto status = cudaEventSynchronize(stop.handle); status != cudaSuccess) {
        return status;
    }
    float milliseconds = 0.0f;
    const auto status = cudaEventElapsedTime(&milliseconds, start.handle, stop.handle);
    if (status == cudaSuccess) {
        milliseconds_per_launch = milliseconds / static_cast<float>(launches);
    }
    return status;
}

} // namespace

extern "C" int qwen_replay_attention(const QwenReplayAttention *input, int launches, float *milliseconds_per_launch) {
    if (input == nullptr || milliseconds_per_launch == nullptr || launches <= 0 || !valid_attention(*input)) {
        return cudaErrorInvalidValue;
    }
    return measure_attention(*input, launches, *milliseconds_per_launch);
}

extern "C" int qwen_decode_attention(const QwenReplayAttention *input) noexcept {
    if (input == nullptr || input->block_tables == nullptr || !valid_attention(*input)) {
        return cudaErrorInvalidValue;
    }
    return enqueue_attention(*input, 1);
}

extern "C" int qwen_decode_write_kv(const float *keys, const float *values, const int *slots, float *key_pool,
                                   float *value_pool, int num_tokens, int num_heads, int head_dim) noexcept {
    if (!keys || !values || !slots || !key_pool || !value_pool || num_tokens <= 0 || num_heads <= 0 || head_dim <= 0) {
        return cudaErrorInvalidValue;
    }
    write_kv_gpu(keys, values, slots, key_pool, value_pool, num_tokens, num_heads, head_dim);
    return cudaGetLastError();
}

extern "C" int qwen_replay_write_kv(const float *keys, const float *values, const int *slots, float *key_pool,
                                   float *value_pool, int num_tokens, int num_heads, int head_dim) {
    const int status = qwen_decode_write_kv(keys, values, slots, key_pool, value_pool, num_tokens, num_heads, head_dim);
    return status == cudaSuccess ? cudaStreamSynchronize(nullptr) : status;
}

extern "C" const char *qwen_replay_cuda_error(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}
