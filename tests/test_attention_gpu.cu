// Checks contiguous GPU attention against the CPU reference and verifies paged KV writes.
#include "attention_cpu.hpp"
#include "attention_gpu.hpp"
#include "paged_attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using namespace std;

// Stops the program if a CUDA call failed. Without this, CUDA errors are silent.
static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        exit(1);
    }
}

// Makes room on the GPU, copies a CPU vector into it, and returns the GPU pointer.
// (template = works for vector<float> and vector<int> alike)
template<typename T>
static T *to_gpu(const vector<T> &x) {
    T *dev;
    check(cudaMalloc(&dev, x.size() * sizeof(T)));
    check(cudaMemcpy(dev, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dev;
}

static bool test_write_kv(int num_heads, int head_dim) {
    const vector<int> slots = {3, 1};
    const int batch_size = static_cast<int>(slots.size());
    const int floats_per_token = num_heads * head_dim;
    vector<float> k_new(static_cast<size_t>(batch_size * floats_per_token));
    vector<float> v_new(k_new.size());
    iota(k_new.begin(), k_new.end(), 10.0f);
    iota(v_new.begin(), v_new.end(), 1000.0f);

    const vector<float> empty_pool(static_cast<size_t>(4 * floats_per_token), -1.0f);
    vector<float> want_k = empty_pool;
    vector<float> want_v = empty_pool;
    // The first request belongs in slot 3, the second in slot 1.
    copy_n(k_new.begin(), floats_per_token, want_k.begin() + 3 * floats_per_token);
    copy_n(v_new.begin(), floats_per_token, want_v.begin() + 3 * floats_per_token);
    copy_n(k_new.begin() + floats_per_token, floats_per_token, want_k.begin() + floats_per_token);
    copy_n(v_new.begin() + floats_per_token, floats_per_token, want_v.begin() + floats_per_token);

    float *k_new_d = to_gpu(k_new);
    float *v_new_d = to_gpu(v_new);
    int *slots_d = to_gpu(slots);
    float *k_pool_d = to_gpu(empty_pool);
    float *v_pool_d = to_gpu(empty_pool);

    write_kv_gpu(k_new_d, v_new_d, slots_d, k_pool_d, v_pool_d, batch_size, num_heads, head_dim);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    vector<float> got_k(empty_pool.size());
    vector<float> got_v(empty_pool.size());
    const size_t pool_bytes = empty_pool.size() * sizeof(float);
    check(cudaMemcpy(got_k.data(), k_pool_d, pool_bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(got_v.data(), v_pool_d, pool_bytes, cudaMemcpyDeviceToHost));

    check(cudaFree(k_new_d));
    check(cudaFree(v_new_d));
    check(cudaFree(slots_d));
    check(cudaFree(k_pool_d));
    check(cudaFree(v_pool_d));

    for (size_t i = 0; i < empty_pool.size(); ++i) {
        if (got_k[i] != want_k[i] || got_v[i] != want_v[i]) {
            printf("FAIL KV write (%d floats per token), pool index %zu (K got %g expected %g, V got %g expected %g)\n",
                   floats_per_token, i, got_k[i], want_k[i], got_v[i], want_v[i]);
            return false;
        }
    }
    printf("ok   KV writes (%d floats per token)\n", floats_per_token);
    return true;
}

int main() {
    const int H = 4, D = 64, max_len = 300;
    vector<int> lens = {1, 300, 129, 77, 256}; // includes 1, max_len, and just over 128
    const int S = lens.size();
    const int chunk = max_len * H * D; // floats per request in the cache

    // Random q and cache. Unused cache slots (t >= lens[s]) are NaN, so if the
    // kernel ever reads one, its answer turns into NaN and the test fails.
    mt19937 rng(0);
    uniform_real_distribution<float> dist(-1, 1);
    vector<float> q(S * H * D), k(S * chunk, NAN), v(S * chunk, NAN);
    for (float &x: q) x = dist(rng);
    for (int s = 0; s < S; s++) {
        for (int i = 0; i < lens[s] * H * D; i++) {
            k[s * chunk + i] = dist(rng);
            v[s * chunk + i] = dist(rng);
        }
    }

    // GPU: copy in, run, copy out.
    float *q_d = to_gpu(q);
    float *k_d = to_gpu(k);
    float *v_d = to_gpu(v);
    int *lens_d = to_gpu(lens);
    float *out_d;
    check(cudaMalloc(&out_d, S * H * D * sizeof(float)));

    attention_gpu(q_d, k_d, v_d, lens_d, out_d, S, max_len, H, D);
    check(cudaGetLastError()); // did the launch work?
    check(cudaDeviceSynchronize()); // wait for the kernel to finish; did it crash?

    vector<float> got(S * H * D);
    check(cudaMemcpy(got.data(), out_d, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // CPU answer: request s's piece of each array looks exactly like step 1's inputs.
    vector<float> want(S * H * D);
    for (int s = 0; s < S; s++) {
        attention_cpu(&q[s * H * D], &k[s * chunk], &v[s * chunk], &want[s * H * D], lens[s], H, D);
    }

    // Compare, and say where the first mismatch is.
    int bad = 0;
    for (int i = 0; i < S * H * D; i++) {
        if (!(fabs(got[i] - want[i]) <= 1e-5f)) {
            if (bad == 0) {
                printf("FAIL first mismatch at request %d, head %d, d %d: got %f want %f\n",
                       i / (H * D), i / D % H, i % D, got[i], want[i]);
            }
            bad++;
        }
    }
    if (bad == 0) printf("ok   gpu matches cpu\n");
    else printf("FAIL %d of %d numbers wrong\n", bad, S * H * D);

    cudaFree(q_d);
    cudaFree(k_d);
    cudaFree(v_d);
    cudaFree(lens_d);
    cudaFree(out_d);

    const bool small_write_ok = test_write_kv(1, 2);
    const bool strided_write_ok = test_write_kv(3, 43);
    return bad == 0 && small_write_ok && strided_write_ok ? 0 : 1;
}
