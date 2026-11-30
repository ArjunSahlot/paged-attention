#include "paged_attention.hpp"

__global__ void write_kv_kernel(const float *k_new, const float *v_new, const int *slots, float *k_pool, float *v_pool,
                  int batch_size, int num_heads, int head_dim) {
    const auto batch_slot = slots[blockIdx.x];
    const auto vec_length = num_heads * head_dim;

    const auto dst_start = batch_slot * vec_length;
    const auto src_start = blockIdx.x * vec_length;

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

// TODO: paged_attention_kernel, copy of attention_kernel where only the k/v address of token t changes

void paged_attention_gpu(const float *q, const float *k_pool, const float *v_pool, const int *block_tables,
                         const int *seq_lens, float *out, int batch_size, int max_blocks_per_seq, int block_size,
                         int num_heads, int head_dim) {
    // TODO: launch paged_attention_kernel, same grid as attention_gpu, scores[] needs max_blocks_per_seq * block_size floats
}
