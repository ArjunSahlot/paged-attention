#include "paged_attention.hpp"

#include <cmath>

static __device__ float dot(const float *a, const float *b, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

__global__ void write_kv_kernel(const float *k_new, const float *v_new, const int *slots, float *k_pool, float *v_pool,
                  int batch_size, int num_heads, int head_dim) {
    const auto batch_slot = slots[blockIdx.x];
    const size_t vec_length = num_heads * head_dim;

    const size_t dst_start = batch_slot * vec_length;
    const size_t src_start = blockIdx.x * vec_length;

    for (auto i = threadIdx.x; i < vec_length; i += blockDim.x) {
        const auto dst_idx = dst_start + i;
        const auto src_idx = src_start + i;

        k_pool[dst_idx] = k_new[src_idx];
        v_pool[dst_idx] = v_new[src_idx];

    }
}

void write_kv_gpu(const float *k_new, const float *v_new, const int *slots, float *k_pool, float *v_pool,
                  int batch_size, int num_heads, int head_dim) {
    write_kv_kernel<<<batch_size, 128>>>(k_new, v_new, slots, k_pool, v_pool, batch_size, num_heads, head_dim);
}

// Where token t of request r lives in the pool, for head h
__device__ const float *kv_row(const float *pool, const int *table, int t, int block_size, int num_heads, int h, int head_dim) {
    int block = table[t / block_size];
    size_t slot = (size_t)block * block_size + t % block_size;
    return pool + (slot * num_heads + h) * head_dim;
}


// copy of attention_kernel where only the k/v address of token t changes
__global__ void paged_attention_kernel(const float *q, const float *k_pool, const float *v_pool, const int *block_tables, const int *seq_lens, float *out,
                                       int max_blocks_per_seq, int block_size, int num_heads, int head_dim) {
    int h = blockIdx.x; // head
    int r = blockIdx.y; // request
    int len = seq_lens[r];


    const int *table = block_tables + r * max_blocks_per_seq;
    const float *q_row = q + (r * num_heads + h) * head_dim;
    float *out_row = out + (r * num_heads + h) * head_dim;

    extern __shared__ float shared[];
    float *reduction = shared;
    float *scores = shared + blockDim.x;
    const auto head_dimf = static_cast<float>(head_dim);
    const float norm = 1.0f / sqrtf(head_dimf);

    // attention scores calc
    reduction[threadIdx.x] = -INFINITY;
    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        scores[t] = norm * dot(q_row, kv_row(k_pool, table, t, block_size, num_heads, h, head_dim), head_dim);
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
    __syncthreads();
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
            acc += scores[t] * kv_row(v_pool, table, t, block_size, num_heads, h, head_dim)[d];
        }
        out_row[d] = acc;
    }
}

void paged_attention_gpu(const float *q, const float *k_pool, const float *v_pool, const int *block_tables, const int *seq_lens,
                         float *out, int batch_size, int max_blocks_per_seq, int block_size, int num_heads, int head_dim) {
    dim3 grid(num_heads, batch_size);
    int threads = 128;
    size_t shared_bytes = (static_cast<size_t>(threads) + max_blocks_per_seq * block_size) * sizeof(float);
    paged_attention_kernel<<<grid, threads, shared_bytes>>>(q, k_pool, v_pool, block_tables, seq_lens, out,
                                                            max_blocks_per_seq, block_size, num_heads, head_dim);
}
