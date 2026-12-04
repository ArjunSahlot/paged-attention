// Fills a paged KV pool the way a server would (BlockManager hands out slots, write_kv_gpu stores each
// step's new k/v), then checks paged_attention_gpu against attention_cpu.
#include "attention_cpu.hpp"
#include "block_manager.hpp"
#include "paged_attention.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace std;

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        exit(1);
    }
}

static void expect(bool condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "FAIL: %s\n", message);
        exit(EXIT_FAILURE);
    }
}

template<typename T>
static T *to_gpu(const vector<T> &x) {
    T *dev;
    check(cudaMalloc(&dev, x.size() * sizeof(T)));
    check(cudaMemcpy(dev, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dev;
}

static bool test_interleaved_blocks() {
    const int H = 4, D = 64, B = 16;
    vector<int> lens = {1, 300, 129, 77, 256, 16}; // 1 token, exactly one block, partial last blocks
    const int S = lens.size();
    int max_len = 0;
    for (int len: lens) max_len = max(max_len, len);
    const int max_blocks = (max_len + B - 1) / B;
    const int num_blocks = S * max_blocks; // enough for everyone
    const int row = H * D;                 // floats per token

    // Pool starts as all NaN: if the kernel reads a slot nobody wrote, the answer turns NaN.
    vector<float> pool_init((size_t)num_blocks * B * row, NAN);
    float *k_pool = to_gpu(pool_init);
    float *v_pool = to_gpu(pool_init);

    // Each request's k and v, contiguous on the CPU: [len][H][D], what attention_cpu wants.
    mt19937 rng(0);
    uniform_real_distribution<float> dist(-1, 1);
    vector<vector<float>> k(S), v(S);
    for (int s = 0; s < S; s++) {
        k[s].resize(lens[s] * row);
        v[s].resize(lens[s] * row);
        for (float &x: k[s]) x = dist(rng);
        for (float &x: v[s]) x = dist(rng);
    }

    // Decode loop: at step t every request still growing gets one token. Requests take turns
    // grabbing blocks, so their blocks end up interleaved in the pool, not contiguous.
    BlockManager bm(num_blocks, B);
    vector<int> ids(S);
    for (int s = 0; s < S; s++) ids[s] = bm.add_request();

    float *k_new, *v_new;
    int *slots_d;
    check(cudaMalloc(&k_new, S * row * sizeof(float)));
    check(cudaMalloc(&v_new, S * row * sizeof(float)));
    check(cudaMalloc(&slots_d, S * sizeof(int)));
    for (int t = 0; t < max_len; t++) {
        vector<int> slots;
        vector<float> kb, vb; // this step's batch: [n][H][D]
        for (int s = 0; s < S; s++) {
            if (t >= lens[s]) continue;
            slots.push_back(bm.append_token(ids[s]));
            kb.insert(kb.end(), k[s].begin() + t * row, k[s].begin() + (t + 1) * row);
            vb.insert(vb.end(), v[s].begin() + t * row, v[s].begin() + (t + 1) * row);
        }
        int n = slots.size();
        check(cudaMemcpy(k_new, kb.data(), kb.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(v_new, vb.data(), vb.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(slots_d, slots.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        write_kv_gpu(k_new, v_new, slots_d, k_pool, v_pool, n, H, D);
        check(cudaGetLastError());
    }

    // Block tables, padded to max_blocks per request. Padding is -1: reading it would crash, not pass silently.
    vector<int> tables(S * max_blocks, -1);
    for (int s = 0; s < S; s++) {
        const vector<int> &blocks = bm.block_table(ids[s]);
        for (size_t i = 0; i < blocks.size(); i++) tables[s * max_blocks + i] = blocks[i];
    }

    vector<float> q(S * row);
    for (float &x: q) x = dist(rng);
    float *q_d = to_gpu(q);
    int *tables_d = to_gpu(tables);
    int *lens_d = to_gpu(lens);
    float *out_d;
    check(cudaMalloc(&out_d, S * row * sizeof(float)));

    paged_attention_gpu(q_d, k_pool, v_pool, tables_d, lens_d, out_d, S, max_blocks, B, H, D);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    vector<float> got(S * row), want(S * row);
    check(cudaMemcpy(got.data(), out_d, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int s = 0; s < S; s++) {
        attention_cpu(&q[s * row], k[s].data(), v[s].data(), &want[s * row], lens[s], H, D);
    }

    int bad = 0;
    for (int i = 0; i < S * row; i++) {
        if (!(fabs(got[i] - want[i]) <= 1e-5f)) {
            if (bad == 0) {
                printf("FAIL first mismatch at request %d, head %d, d %d: got %f want %f\n",
                       i / row, i / D % H, i % D, got[i], want[i]);
            }
            bad++;
        }
    }
    if (bad == 0) printf("ok   paged gpu matches cpu\n");
    else printf("FAIL %d of %d numbers wrong\n", bad, S * row);

    cudaFree(k_pool);
    cudaFree(v_pool);
    cudaFree(k_new);
    cudaFree(v_new);
    cudaFree(slots_d);
    cudaFree(q_d);
    cudaFree(tables_d);
    cudaFree(lens_d);
    cudaFree(out_d);
    return bad == 0;
}

static bool test_block_reuse() {
    constexpr int block_size = 2, num_blocks = 3, max_blocks = 2;
    constexpr int num_heads = 1, head_dim = 1, batch_size = 2;
    BlockManager bm(num_blocks, block_size);
    const int continuing = bm.add_request();
    const int retiring = bm.add_request();
    expect(continuing >= 0 && retiring >= 0, "initial requests fit in the pool");

    const vector<float> continuing_k{0.0f, 1.0f, 2.0f};
    const vector<float> continuing_v{1.0f, 4.0f, 9.0f};
    const vector<float> replacement_k{-1.0f};
    const vector<float> replacement_v{-8.0f};
    const vector<float> empty_pool(num_blocks * block_size, NAN);
    float *k_pool = to_gpu(empty_pool);
    float *v_pool = to_gpu(empty_pool);

    const auto write_step = [&](const vector<int> &slots, const vector<float> &keys, const vector<float> &values) {
        for (int slot : slots) {
            expect(slot >= 0 && slot < num_blocks * block_size, "append returned a valid slot");
        }
        int *slots_d = to_gpu(slots);
        float *keys_d = to_gpu(keys);
        float *values_d = to_gpu(values);
        write_kv_gpu(keys_d, values_d, slots_d, k_pool, v_pool, static_cast<int>(slots.size()), num_heads, head_dim);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        check(cudaFree(slots_d));
        check(cudaFree(keys_d));
        check(cudaFree(values_d));
    };

    const int retiring_first_slot = bm.append_token(retiring);
    write_step({bm.append_token(continuing), retiring_first_slot},
               {continuing_k[0], 32.0f}, {continuing_v[0], 40.0f});
    write_step({bm.append_token(continuing), bm.append_token(retiring)},
               {continuing_k[1], 32.0f}, {continuing_v[1], 50.0f});
    write_step({bm.append_token(continuing)}, {continuing_k[2]}, {continuing_v[2]});

    bm.free_request(retiring);
    const int replacement = bm.add_request();
    expect(replacement >= 0, "replacement request fits after retirement");
    const int reused_slot = bm.append_token(replacement);
    expect(reused_slot == retiring_first_slot, "replacement uses the retired request's block");
    // The second slot still holds the retired request's high-scoring key and distinct value.
    write_step({reused_slot}, replacement_k, replacement_v);

    const auto &continuing_blocks = bm.block_table(continuing);
    const auto &replacement_blocks = bm.block_table(replacement);
    expect(continuing_blocks.size() == 2 && replacement_blocks.size() == 1,
           "expected two continuing blocks and one reused block");
    const vector<int> tables{continuing_blocks[0], continuing_blocks[1], replacement_blocks[0], -1};
    const vector<int> lens{bm.seq_len(continuing), bm.seq_len(replacement)};
    expect(lens[0] == 3 && lens[1] == 1, "request lengths after block reuse");
    const vector<float> q{1.0f, 1.0f};

    int *tables_d = to_gpu(tables);
    int *lens_d = to_gpu(lens);
    float *q_d = to_gpu(q);
    float *out_d;
    check(cudaMalloc(&out_d, batch_size * sizeof(float)));
    paged_attention_gpu(q_d, k_pool, v_pool, tables_d, lens_d, out_d, batch_size, max_blocks, block_size,
                        num_heads, head_dim);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    float got[batch_size], want[batch_size];
    check(cudaMemcpy(got, out_d, sizeof(got), cudaMemcpyDeviceToHost));
    attention_cpu(&q[0], continuing_k.data(), continuing_v.data(), &want[0], lens[0], num_heads, head_dim);
    attention_cpu(&q[1], replacement_k.data(), replacement_v.data(), &want[1], lens[1], num_heads, head_dim);

    check(cudaFree(tables_d));
    check(cudaFree(lens_d));
    check(cudaFree(q_d));
    check(cudaFree(out_d));
    check(cudaFree(k_pool));
    check(cudaFree(v_pool));

    const char *requests[batch_size] = {"continuing", "replacement"};
    bool ok = true;
    for (int r = 0; r < batch_size; ++r) {
        if (!(fabs(got[r] - want[r]) <= 1e-5f)) {
            fprintf(stderr, "FAIL after block reuse for %s request: got %g want %g\n", requests[r], got[r], want[r]);
            ok = false;
        }
    }
    if (ok) puts("ok   paged gpu matches cpu after block reuse");
    return ok;
}

int main() {
    const bool interleaved_ok = test_interleaved_blocks();
    const bool reuse_ok = test_block_reuse();
    return interleaved_ok && reuse_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
