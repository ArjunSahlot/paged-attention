#include "attention_cpu.hpp"
#include "attention_gpu.hpp"
#include "paged_attention.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>

using namespace std;

const int H = 32, D = 128, REPS = 10;

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        exit(1);
    }
}

// Average ms per call of run(), after one warmup call
template<class F>
float time_ms(F run) {
    run();

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    check(cudaEventRecord(start));
    for (int i = 0; i < REPS; i++) run();
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    check(cudaGetLastError());

    float ms;
    check(cudaEventElapsedTime(&ms, start, stop));

    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    return ms / REPS;
}

// k, v: [batch_size][seq_len][H][D]
float time_contiguous(int batch_size, int seq_len) {
    size_t kv_bytes = (size_t)batch_size * seq_len * H * D * sizeof(float);
    size_t q_bytes = (size_t)batch_size * H * D * sizeof(float);

    float *k, *v, *q, *out;
    check(cudaMalloc(&k, kv_bytes));
    check(cudaMalloc(&v, kv_bytes));
    check(cudaMalloc(&q, q_bytes));
    check(cudaMalloc(&out, q_bytes));
    check(cudaMemset(k, 0, kv_bytes));
    check(cudaMemset(v, 0, kv_bytes));
    check(cudaMemset(q, 0, q_bytes));

    vector<int> seq_lens(batch_size, seq_len);
    int *ptr;
    check(cudaMalloc(&ptr, seq_lens.size() * sizeof(int)));
    check(cudaMemcpy(ptr, seq_lens.data(), seq_lens.size() * sizeof(int), cudaMemcpyHostToDevice));

    float ms = time_ms([&] { attention_gpu(q, k, v, ptr, out, batch_size, seq_len, H, D); });

    cudaFree(k);
    cudaFree(v);
    cudaFree(q);
    cudaFree(out);
    cudaFree(ptr);
    return ms;
}

// CPU does it one req at a time
float time_cpu(int batch_size, int seq_len) {
    size_t chunk = (size_t)seq_len * H * D;
    vector<float> k(batch_size*chunk), v(batch_size*chunk), q(batch_size*H*D), out(batch_size*H*D);

    auto start = chrono::steady_clock::now();
    for (int r = 0; r < batch_size; r++) {
        attention_cpu(&q[r*H*D], &k[r*chunk], &v[r*chunk], &out[r*H*D], seq_len, H, D);
    }
    auto stop = chrono::steady_clock::now();
    return chrono::duration<float, milli>(stop - start).count();
}

// k_pool, v_pool: [batch_size * seq_len][H][D], each request's blocks scattered in random order
float time_paged(int batch_size, int seq_len, int block_size) {
    size_t kv_bytes = (size_t)batch_size * seq_len * H * D * sizeof(float);
    size_t q_bytes = (size_t)batch_size * H * D * sizeof(float);

    float *k, *v, *q, *out;
    check(cudaMalloc(&k, kv_bytes));
    check(cudaMalloc(&v, kv_bytes));
    check(cudaMalloc(&q, q_bytes));
    check(cudaMalloc(&out, q_bytes));
    check(cudaMemset(k, 0, kv_bytes));
    check(cudaMemset(v, 0, kv_bytes));
    check(cudaMemset(q, 0, q_bytes));

    // Every block in the pool, shuffled, then dealt out: request r gets tables[r*max_blocks .. +max_blocks)
    int max_blocks = seq_len / block_size;
    vector<int> tables(batch_size * max_blocks);
    for (int i = 0; i < tables.size(); i++) {
        tables[i] = i;
    }
    mt19937 rng(0);
    shuffle(tables.begin(), tables.end(), rng);

    vector<int> seq_lens(batch_size, seq_len);
    int *lens_ptr, *tables_ptr;
    check(cudaMalloc(&lens_ptr, seq_lens.size() * sizeof(int)));
    check(cudaMalloc(&tables_ptr, tables.size() * sizeof(int)));
    check(cudaMemcpy(lens_ptr, seq_lens.data(), seq_lens.size() * sizeof(int), cudaMemcpyHostToDevice));
    check(cudaMemcpy(tables_ptr, tables.data(), tables.size() * sizeof(int), cudaMemcpyHostToDevice));

    float ms = time_ms([&] {
        paged_attention_gpu(q, k, v, tables_ptr, lens_ptr, out, batch_size, max_blocks, block_size, H, D);
    });

    cudaFree(k);
    cudaFree(v);
    cudaFree(q);
    cudaFree(out);
    cudaFree(lens_ptr);
    cudaFree(tables_ptr);
    return ms;
}

// gb_per_s = bytes of k and v read / time
void print_row(const char *kernel, int batch_size, int seq_len, int block_size, float ms) {
    double bytes = 2.0 * batch_size * seq_len * H * D * sizeof(float);
    double gbps = bytes / (ms * 1e6);
    printf("%s,%d,%d,%d,%.4f,%.1f\n", kernel, batch_size, seq_len, block_size, ms, gbps);
}

int main() {
    printf("kernel,batch_size,seq_len,block_size,ms,gb_per_s\n");
    for (int batch_size: {8, 32}) {
        for (int seq_len: {512, 2048}) {
            print_row("cpu",        batch_size, seq_len, seq_len, time_cpu(batch_size, seq_len));
            print_row("contiguous", batch_size, seq_len, seq_len, time_contiguous(batch_size, seq_len));
            for (int block_size: {8, 16, 32, 64, 128}) {
                print_row("paged", batch_size, seq_len, block_size, time_paged(batch_size, seq_len, block_size));
            }
        }
    }
}
