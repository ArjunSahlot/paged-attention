// Kernel measurements for the slides. Writes CSVs to the directory given as argv[1]:
//   kernel_seqlen.csv   ms vs context length: cpu, contiguous, paged (block 16)
//   kernel_block.csv    ms vs block size: paged with blocks in order vs shuffled, contiguous baseline
//   (stream_read row)   a plain float4 read of the same bytes: the bandwidth this GPU can actually reach
// Every GPU point is the median of TRIALS rounds of REPS launches; configs run in a shuffled order each
// round so laptop clock/thermal drift hits all of them equally. ms_lo/ms_hi are the interquartile
// range; *_raw.csv keeps every round.
#include "attention_cpu.hpp"
#include "attention_gpu.hpp"
#include "paged_attention.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace std;

const int H = 32, D = 128, REPS = 10, TRIALS = 25;

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        exit(1);
    }
}

struct Timing {
    float median, lo, hi;
};

__global__ void fill_kernel(float *x, size_t n, float scale) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        x[i] = scale * __sinf(0.001f * (float)(i % 100003));
    }
}

// Reads every float once (float4 loads), the best case for a bandwidth-bound kernel
__global__ void read_kernel(const float4 *x, size_t n, float *sink) {
    float acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float4 v = x[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 12345.f) *sink = acc; // keeps the loads alive
}

static int *to_gpu(const vector<int> &x) {
    int *dev;
    check(cudaMalloc(&dev, x.size() * sizeof(int)));
    check(cudaMemcpy(dev, x.data(), x.size() * sizeof(int), cudaMemcpyHostToDevice));
    return dev;
}

// One KV pool shared by every measurement, so all configs read the same physical memory
const size_t POOL_TOKENS = 16 * 8192;
float *K, *V, *Q, *OUT, *SINK;

// A measurement: setup() uploads its tables, run() launches the kernel once
struct Config {
    string kernel;
    int batch, seq_len, block_size;
    function<void()> run;
    vector<float> ms;
};

Config contiguous(int batch, int seq_len) {
    int *lens = to_gpu(vector<int>(batch, seq_len));
    return {"contiguous", batch, seq_len, seq_len,
            [=] { attention_gpu(Q, K, V, lens, OUT, batch, seq_len, H, D); }, {}};
}

// shuffled = blocks scattered randomly over the pool (a long-running server); in order = request r owns
// one contiguous run of blocks (same addresses as the contiguous cache)
Config paged(const char *name, int batch, int seq_len, int block_size, bool shuffled) {
    int max_blocks = seq_len / block_size;
    vector<int> tables(batch * max_blocks);
    iota(tables.begin(), tables.end(), 0);
    if (shuffled) {
        // scatter over the whole pool, not just the first batch*seq_len tokens
        vector<int> all((int)(POOL_TOKENS / block_size));
        iota(all.begin(), all.end(), 0);
        mt19937 rng(block_size);
        shuffle(all.begin(), all.end(), rng);
        copy(all.begin(), all.begin() + (long)tables.size(), tables.begin());
    }
    int *lens = to_gpu(vector<int>(batch, seq_len));
    int *tab = to_gpu(tables);
    return {name, batch, seq_len, block_size,
            [=] { paged_attention_gpu(Q, K, V, tab, lens, OUT, batch, max_blocks, block_size, H, D); }, {}};
}

Config stream_read(int batch, int seq_len) {
    size_t n4 = (size_t)batch * seq_len * H * D / 4;
    return {"stream_read", batch, seq_len, 0, [=] {
                read_kernel<<<46 * 32, 256>>>((const float4 *)K, n4, SINK);
                read_kernel<<<46 * 32, 256>>>((const float4 *)V, n4, SINK);
            }, {}};
}

// Rounds of every config in a fresh random order, so clock/thermal drift spreads evenly over all configs
void measure(vector<Config> &configs) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    vector<int> order(configs.size());
    iota(order.begin(), order.end(), 0);
    mt19937 rng(1);
    for (Config &c: configs) c.run(); // warmup
    for (int round = 0; round < TRIALS; round++) {
        shuffle(order.begin(), order.end(), rng);
        for (int i: order) {
            configs[i].run();
            check(cudaEventRecord(start));
            for (int r = 0; r < REPS; r++) configs[i].run();
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            configs[i].ms.push_back(ms / REPS);
        }
    }
    check(cudaGetLastError());
}

Timing summarize(vector<float> ms) {
    sort(ms.begin(), ms.end());
    return {ms[ms.size() / 2], ms[ms.size() / 4], ms[ms.size() * 3 / 4]}; // median + interquartile range
}

float cpu_ms(int batch, int seq_len) {
    size_t chunk = (size_t)seq_len * H * D;
    vector<float> k(batch * chunk, 0.5f), v(batch * chunk, 1.0f), q(batch * H * D, 0.5f), out(batch * H * D);
    auto start = chrono::steady_clock::now();
    for (int r = 0; r < batch; r++) {
        attention_cpu(&q[r * H * D], &k[r * chunk], &v[r * chunk], &out[r * H * D], seq_len, H, D);
    }
    return chrono::duration<float, milli>(chrono::steady_clock::now() - start).count();
}

double gb(int batch, int seq_len) { return 2.0 * batch * seq_len * H * D * sizeof(float) / 1e9; }

int main(int argc, char **argv) {
    string dir = argc > 1 ? argv[1] : ".";
    size_t pool_floats = POOL_TOKENS * H * D;
    check(cudaMalloc(&K, pool_floats * sizeof(float)));
    check(cudaMalloc(&V, pool_floats * sizeof(float)));
    check(cudaMalloc(&Q, 64 * H * D * sizeof(float)));
    check(cudaMalloc(&OUT, 64 * H * D * sizeof(float)));
    check(cudaMalloc(&SINK, sizeof(float)));
    fill_kernel<<<1024, 256>>>(K, pool_floats, 0.5f);
    fill_kernel<<<1024, 256>>>(V, pool_floats, 1.0f);
    fill_kernel<<<64, 256>>>(Q, 64 * H * D, 0.5f);
    check(cudaDeviceSynchronize());

    auto write = [&](const char *name, vector<Config> &configs) {
        FILE *f = fopen((dir + "/" + name).c_str(), "w");
        fprintf(f, "kernel,batch,seq_len,block_size,ms,ms_lo,ms_hi,gb_per_s\n");
        for (Config &c: configs) {
            Timing t = summarize(c.ms);
            double gbs = gb(c.batch, c.seq_len) / (t.median / 1e3);
            fprintf(f, "%s,%d,%d,%d,%.4f,%.4f,%.4f,%.1f\n", c.kernel.c_str(), c.batch, c.seq_len, c.block_size,
                    t.median, t.lo, t.hi, gbs);
            printf("%-16s B=%-3d L=%-5d bs=%-5d %8.3f ms [%7.3f, %7.3f]  %6.1f GB/s\n", c.kernel.c_str(), c.batch,
                   c.seq_len, c.block_size, t.median, t.lo, t.hi, gbs);
        }
        fclose(f);
        // every round's timing, so the plots can compare kernels measured in the same round
        string raw = string(name).replace(string(name).find(".csv"), 4, "_raw.csv");
        f = fopen((dir + "/" + raw).c_str(), "w");
        fprintf(f, "kernel,batch,seq_len,block_size,round,ms\n");
        for (Config &c: configs) {
            for (size_t i = 0; i < c.ms.size(); i++) {
                fprintf(f, "%s,%d,%d,%d,%zu,%.4f\n", c.kernel.c_str(), c.batch, c.seq_len, c.block_size, i, c.ms[i]);
            }
        }
        fclose(f);
    };

    // Context length sweep
    vector<Config> seqlen;
    const int B = 16;
    for (int L: {128, 256, 512, 1024, 2048, 4096, 8192}) {
        seqlen.push_back(contiguous(B, L));
        seqlen.push_back(paged("paged", B, L, 16, true));
    }
    seqlen.push_back(stream_read(32, 2048));
    measure(seqlen);
    for (int L: {128, 256, 512, 1024, 2048, 4096, 8192}) {
        float c = cpu_ms(B, L);
        seqlen.push_back({"cpu", B, L, L, nullptr, {c}});
    }
    write("kernel_seqlen.csv", seqlen);

    // Block size sweep at 32 requests x 2048 tokens (2.1 GB of KV, far past the 36 MB L2)
    vector<Config> block;
    block.push_back(contiguous(32, 2048));
    block.push_back(stream_read(32, 2048));
    for (int bs: {1, 2, 4, 8, 16, 32, 64, 128, 256, 512}) {
        block.push_back(paged("paged_shuffled", 32, 2048, bs, true));
        block.push_back(paged("paged_in_order", 32, 2048, bs, false));
    }
    measure(block);
    write("kernel_block.csv", block);
}
