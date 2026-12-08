#include "block_manager.hpp"
#include "paged_attention.hpp"

#include "../tests/cuda_test_support.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <vector>

namespace {

using test::check_cuda;
using test::DeviceBuffer;
using test::expect;

constexpr int block_size = 16;
constexpr int num_heads = 8;
constexpr int head_dim = 128;
constexpr std::size_t requests_per_batch = 16;
constexpr std::size_t prompt_length = 512;
constexpr std::size_t blocks_per_prompt = prompt_length / block_size;
constexpr std::size_t elements_per_token = num_heads * head_dim;
constexpr std::size_t elements_per_block = block_size * elements_per_token;
constexpr std::size_t total_tokens = requests_per_batch * prompt_length;
constexpr std::size_t pool_elements = total_tokens * elements_per_token;
constexpr int pool_blocks = static_cast<int>(requests_per_batch * blocks_per_prompt);

struct Workload {
    std::size_t shared_prefix_tokens;
    std::array<std::vector<int>, requests_per_batch> prompts;
    std::vector<float> keys;
    std::vector<float> values;
};

Workload make_workload(std::size_t shared_prefix_tokens) {
    Workload workload{shared_prefix_tokens, {}, std::vector<float>(pool_elements), std::vector<float>(pool_elements)};
    for (std::size_t request = 0; request < requests_per_batch; ++request) {
        auto &prompt = workload.prompts[request];
        prompt.reserve(prompt_length);
        for (std::size_t token = 0; token < prompt_length; ++token) {
            const auto token_id = token < shared_prefix_tokens ? token : (request + 1) * prompt_length + token;
            prompt.push_back(static_cast<int>(token_id));
            const auto offset = (request * prompt_length + token) * elements_per_token;
            const float key = static_cast<float>(token_id + 1);
            std::fill_n(workload.keys.data() + offset, elements_per_token, key);
            std::fill_n(workload.values.data() + offset, elements_per_token, -key);
        }
    }
    return workload;
}

struct DeviceBuffers {
    explicit DeviceBuffers(const Workload &workload)
        : prompt_keys(workload.keys), prompt_values(workload.values), key_pool(pool_elements),
          value_pool(pool_elements), slots(prompt_length) {}

    DeviceBuffer<float> prompt_keys;
    DeviceBuffer<float> prompt_values;
    DeviceBuffer<float> key_pool;
    DeviceBuffer<float> value_pool;
    DeviceBuffer<int> slots;
};

struct ReplayResult {
    std::array<int, requests_per_batch> request_ids{};
    std::size_t tokens_written = 0;
    int live_blocks = 0;
    double milliseconds = 0;
};

ReplayResult replay_prefill(const Workload &workload, DeviceBuffers &device, BlockManager &manager, bool reuse_prefix) {
    ReplayResult result;
    std::vector<int> slots;
    slots.reserve(prompt_length);

    const auto start = std::chrono::steady_clock::now();
    for (std::size_t request = 0; request < requests_per_batch; ++request) {
        const auto &prompt = workload.prompts[request];
        const int id = reuse_prefix ? manager.add_request(prompt) : manager.add_request();
        expect(id >= 0, "benchmark prompt fits in the pool");
        result.request_ids[request] = id;

        const auto cached_tokens = static_cast<std::size_t>(manager.seq_len(id));
        slots.clear();
        for (std::size_t token = cached_tokens; token < prompt.size(); ++token) {
            const int slot = manager.append_token(id);
            expect(slot >= 0, "benchmark token fits in the pool");
            slots.push_back(slot);
        }

        if (!slots.empty()) {
            const auto offset = (request * prompt_length + cached_tokens) * elements_per_token;
            device.slots.upload(slots);
            write_kv_gpu(device.prompt_keys.data() + offset, device.prompt_values.data() + offset,
                         device.slots.data(), device.key_pool.data(), device.value_pool.data(),
                         static_cast<int>(slots.size()), num_heads, head_dim);
            test::finish_kernel("prefix replay KV write");
            result.tokens_written += slots.size();
        }
        if (reuse_prefix) {
            manager.cache_ready_prefix(id, prompt);
        }
    }
    const auto stop = std::chrono::steady_clock::now();
    result.milliseconds = std::chrono::duration<double, std::milli>(stop - start).count();
    result.live_blocks = pool_blocks - manager.num_free_blocks();
    return result;
}

void verify_kv(const Workload &workload, const DeviceBuffers &device, const BlockManager &manager,
               const ReplayResult &result) {
    const auto keys = device.key_pool.download();
    const auto values = device.value_pool.download();
    for (std::size_t request = 0; request < requests_per_batch; ++request) {
        const auto &blocks = manager.block_table(result.request_ids[request]);
        expect(blocks.size() == blocks_per_prompt, "prefill completed every logical block");
        for (std::size_t block = 0; block < blocks.size(); ++block) {
            expect(blocks[block] >= 0 && blocks[block] < pool_blocks, "block table entry points into the GPU pool");
            const auto source = (request * blocks_per_prompt + block) * elements_per_block;
            const auto destination = static_cast<std::size_t>(blocks[block]) * elements_per_block;
            const auto *expected_keys = workload.keys.data() + source;
            const auto *expected_values = workload.values.data() + source;
            expect(std::equal(expected_keys, expected_keys + elements_per_block, keys.data() + destination),
                   "physical block contains the expected keys");
            expect(std::equal(expected_values, expected_values + elements_per_block, values.data() + destination),
                   "physical block contains the expected values");
        }
    }
}

void benchmark(const Workload &workload, DeviceBuffers &device, bool reuse_prefix) {
    check_cuda(cudaMemset(device.key_pool.data(), 0, pool_elements * sizeof(float)), "clear key pool");
    check_cuda(cudaMemset(device.value_pool.data(), 0, pool_elements * sizeof(float)), "clear value pool");
    BlockManager warmup_cache(pool_blocks, block_size);
    const auto warmup = replay_prefill(workload, device, warmup_cache, reuse_prefix);
    verify_kv(workload, device, warmup_cache, warmup);

    const auto full_prefix_blocks = workload.shared_prefix_tokens / block_size;
    const auto blocks_reused = reuse_prefix ? (requests_per_batch - 1) * full_prefix_blocks : 0;
    const auto tokens_reused = blocks_reused * block_size;
    expect(warmup.tokens_written == total_tokens - tokens_reused, "replay writes only uncached tokens");
    expect(warmup.live_blocks == pool_blocks - static_cast<int>(blocks_reused), "replay occupies the expected blocks");

    std::array<double, 7> milliseconds{};
    for (double &sample : milliseconds) {
        BlockManager cache(pool_blocks, block_size);
        const auto result = replay_prefill(workload, device, cache, reuse_prefix);
        expect(result.tokens_written == warmup.tokens_written && result.live_blocks == warmup.live_blocks,
               "replays use the same tokens and blocks");
        sample = result.milliseconds;
    }
    std::sort(milliseconds.begin(), milliseconds.end());
    std::printf("%zu,%s,%zu,%zu,%d,%zu,%zu,%d,%.3f\n", workload.shared_prefix_tokens,
                reuse_prefix ? "enabled" : "disabled", requests_per_batch, prompt_length, block_size,
                tokens_reused, warmup.tokens_written, warmup.live_blocks, milliseconds[milliseconds.size() / 2]);
}

}

int main() {
    std::puts("shared_prefix_tokens,prefix_cache,requests,prompt_tokens,block_size,reused_tokens,kv_tokens_written,"
              "live_blocks,median_replay_ms");
    for (std::size_t shared_prefix_tokens : {0u, 256u, 391u}) {
        const auto workload = make_workload(shared_prefix_tokens);
        DeviceBuffers device(workload);
        benchmark(workload, device, false);
        benchmark(workload, device, true);
    }
}
