#include "attention_gpu.hpp"

#include <cmath>

// same as cpu dot
__device__ float dot(const float *a, const float *b, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

// One block per (head, request). For now each block has one thread, which does everything
__global__ void attention_kernel(const float *q, const float *k_cache, const float *v_cache, const int *seq_lens,
                                 float *out, int max_seq_len, int num_heads, int head_dim) {
    int h = blockIdx.x; // head
    int r = blockIdx.y; // request
    int len = seq_lens[r];

    const size_t chunk = static_cast<size_t>(r) * max_seq_len * num_heads * head_dim;
    const float *k = k_cache + chunk;
    const float *v = v_cache + chunk;
    const float *q_row = q + (r * num_heads + h) * head_dim;
    float *out_row = out + (r * num_heads + h) * head_dim;

    extern __shared__ float shared[];
    float *reduction = shared;
    float *scores = reduction + blockDim.x;
    const auto head_dimf = static_cast<float>(head_dim);
    const float norm = 1.0f / sqrtf(head_dimf);

    // attention scores calc
    reduction[threadIdx.x] = -INFINITY;
    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        scores[t] = norm * dot(q_row, k + (t * num_heads + h) * head_dim, head_dim);
        reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], scores[t]);
    }

    // max reduction
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    float m = reduction[0];  // max reduction result
    __syncthreads();

    // softmax
    reduction[threadIdx.x] = 0;
    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        scores[t] = expf(scores[t] - m);
        reduction[threadIdx.x] += scores[t];
    }

    // sum reduction
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float sum = reduction[0];  // sum reduction result

    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        scores[t] /= sum;
    }
    __syncthreads();

    // blend the attention
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0;
        for (int t = 0; t < len; t++) {
            acc += scores[t] * v[(t * num_heads + h) * head_dim + d];
        }
        out_row[d] = acc;
    }
}

// Runs on the CPU: picks the grid shape and launches the kernel.
void attention_gpu(const float *q, const float *k_cache, const float *v_cache, const int *seq_lens, float *out,
                   int num_seqs, int max_seq_len, int num_heads, int head_dim) {
    dim3 grid(num_heads, num_seqs);
    int threads = 128; // power of two: the reductions halve the stride each step
    size_t shared_bytes = (static_cast<size_t>(threads) + max_seq_len) * sizeof(float);
    attention_kernel<<<grid, threads, shared_bytes>>>(q, k_cache, v_cache, seq_lens, out, max_seq_len, num_heads,
                                                      head_dim);
}
