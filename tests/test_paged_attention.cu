#include "attention_cpu.hpp"
#include "block_manager.hpp"
#include "cuda_test_support.cuh"
#include "paged_attention.hpp"

#include <algorithm>
#include <random>

namespace {

using test::DeviceBuffer;
using test::expect;

struct TokenHistory {
    std::vector<float> keys;
    std::vector<float> values;
};

// The tests assign slots and manage request lifetimes. This fixture owns the GPU buffers.
class PagedCache {
public:
    PagedCache(int num_blocks, int block_size, int num_heads, int head_dim, std::size_t batch_capacity)
        : block_size_(block_size), num_heads_(num_heads), head_dim_(head_dim),
          slot_count_(num_blocks * block_size),
          elements_per_token_(static_cast<std::size_t>(num_heads) * head_dim),
          key_pool_(slot_count_ * elements_per_token_), value_pool_(slot_count_ * elements_per_token_),
          new_keys_(batch_capacity * elements_per_token_), new_values_(batch_capacity * elements_per_token_),
          write_slots_(batch_capacity) {
        // NaNs make reads from unwritten slots visible in the output comparison.
        const std::vector<float> unused_pool(slot_count_ * elements_per_token_, NAN);
        key_pool_.upload(unused_pool);
        value_pool_.upload(unused_pool);
    }

    void write(const std::vector<int> &slots, const std::vector<float> &keys, const std::vector<float> &values) {
        for (int slot : slots) {
            expect(slot >= 0 && slot < slot_count_, "append returned a valid slot");
        }
        const std::size_t elements = slots.size() * elements_per_token_;
        expect(keys.size() == elements && values.size() == elements, "each slot has a key and value");

        write_slots_.upload(slots);
        new_keys_.upload(keys);
        new_values_.upload(values);
        write_kv_gpu(new_keys_.data(), new_values_.data(), write_slots_.data(), key_pool_.data(), value_pool_.data(),
                     static_cast<int>(slots.size()), num_heads_, head_dim_);
        test::finish_kernel("paged KV write");
    }

    std::vector<float> attend(const std::vector<float> &queries, const std::vector<int> &block_tables,
                              const std::vector<int> &sequence_lengths, int blocks_per_request) const {
        const DeviceBuffer<float> device_queries(queries);
        const DeviceBuffer<int> device_tables(block_tables);
        const DeviceBuffer<int> device_lengths(sequence_lengths);
        DeviceBuffer<float> device_output(queries.size());

        paged_attention_gpu(device_queries.data(), key_pool_.data(), value_pool_.data(), device_tables.data(),
                            device_lengths.data(), device_output.data(), static_cast<int>(sequence_lengths.size()),
                            blocks_per_request, block_size_, num_heads_, head_dim_);
        test::finish_kernel("paged attention");
        return device_output.download();
    }

private:
    int block_size_;
    int num_heads_;
    int head_dim_;
    int slot_count_;
    std::size_t elements_per_token_;
    DeviceBuffer<float> key_pool_;
    DeviceBuffer<float> value_pool_;
    DeviceBuffer<float> new_keys_;
    DeviceBuffer<float> new_values_;
    DeviceBuffer<int> write_slots_;
};

std::vector<int> pack_block_tables(const BlockManager &manager, const std::vector<int> &requests,
                                   std::size_t blocks_per_request) {
    std::vector<int> tables(requests.size() * blocks_per_request, -1);
    for (std::size_t request = 0; request < requests.size(); ++request) {
        const auto &blocks = manager.block_table(requests[request]);
        expect(blocks.size() <= blocks_per_request, "request fits in its block table row");
        std::copy(blocks.begin(), blocks.end(), tables.data() + request * blocks_per_request);
    }
    return tables;
}

std::vector<float> reference_attention(const std::vector<float> &queries, const std::vector<TokenHistory> &histories,
                                       const std::vector<int> &sequence_lengths, int num_heads, int head_dim) {
    const std::size_t elements_per_token = static_cast<std::size_t>(num_heads) * head_dim;
    std::vector<float> expected(queries.size());
    for (std::size_t request = 0; request < histories.size(); ++request) {
        const std::size_t query_start = request * elements_per_token;
        attention_cpu(queries.data() + query_start, histories[request].keys.data(), histories[request].values.data(),
                      expected.data() + query_start, sequence_lengths[request], num_heads, head_dim);
    }
    return expected;
}

bool test_interleaved_blocks() {
    constexpr int num_heads = 4;
    constexpr int head_dim = 64;
    constexpr int block_size = 16;
    constexpr int elements_per_token = num_heads * head_dim;
    const std::vector<int> sequence_lengths{1, 300, 129, 77, 256, 16};
    const int longest_sequence = *std::max_element(sequence_lengths.begin(), sequence_lengths.end());
    const int blocks_per_request = (longest_sequence + block_size - 1) / block_size;
    const int num_blocks = static_cast<int>(sequence_lengths.size()) * blocks_per_request;
    BlockManager manager(num_blocks, block_size);
    PagedCache cache(num_blocks, block_size, num_heads, head_dim, sequence_lengths.size());

    std::mt19937 rng(0);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    const auto random_value = [&] { return distribution(rng); };
    std::vector<TokenHistory> histories(sequence_lengths.size());
    std::vector<int> requests;
    for (std::size_t request = 0; request < histories.size(); ++request) {
        auto &history = histories[request];
        history.keys.resize(sequence_lengths[request] * elements_per_token);
        history.values.resize(history.keys.size());
        std::generate(history.keys.begin(), history.keys.end(), random_value);
        std::generate(history.values.begin(), history.values.end(), random_value);

        const int id = manager.add_request();
        expect(id >= 0, "all interleaved requests fit in the pool");
        requests.push_back(id);
    }

    // Growing all requests one token at a time interleaves their physical blocks.
    for (int token = 0; token < longest_sequence; ++token) {
        std::vector<int> slots;
        std::vector<float> keys;
        std::vector<float> values;
        const int token_start = token * elements_per_token;
        for (std::size_t request = 0; request < histories.size(); ++request) {
            if (token >= sequence_lengths[request]) continue;
            slots.push_back(manager.append_token(requests[request]));

            const auto key = histories[request].keys.begin() + token_start;
            const auto value = histories[request].values.begin() + token_start;
            keys.insert(keys.end(), key, key + elements_per_token);
            values.insert(values.end(), value, value + elements_per_token);
        }
        cache.write(slots, keys, values);
    }

    std::vector<float> queries(requests.size() * elements_per_token);
    std::generate(queries.begin(), queries.end(), random_value);
    const auto tables = pack_block_tables(manager, requests, blocks_per_request);
    const auto actual = cache.attend(queries, tables, sequence_lengths, blocks_per_request);
    const auto expected = reference_attention(queries, histories, sequence_lengths, num_heads, head_dim);

    return test::expect_close("paged attention over interleaved blocks", actual, expected);
}

bool test_block_reuse() {
    constexpr int num_blocks = 3;
    constexpr int block_size = 2;
    constexpr int blocks_per_request = 2;
    constexpr int num_heads = 1;
    constexpr int head_dim = 1;
    constexpr int batch_capacity = 2;
    BlockManager manager(num_blocks, block_size);
    PagedCache cache(num_blocks, block_size, num_heads, head_dim, batch_capacity);

    const int continuing = manager.add_request();
    const int retiring = manager.add_request();
    expect(continuing >= 0 && retiring >= 0, "initial requests fit in the pool");
    const TokenHistory continuing_history{{0.0f, 1.0f, 2.0f}, {1.0f, 4.0f, 9.0f}};
    const TokenHistory replacement_history{{-1.0f}, {-8.0f}};

    const int retired_first_slot = manager.append_token(retiring);
    cache.write({manager.append_token(continuing), retired_first_slot},
                {continuing_history.keys[0], 32.0f}, {continuing_history.values[0], 40.0f});
    cache.write({manager.append_token(continuing), manager.append_token(retiring)},
                {continuing_history.keys[1], 32.0f}, {continuing_history.values[1], 50.0f});
    cache.write({manager.append_token(continuing)}, {continuing_history.keys[2]}, {continuing_history.values[2]});

    manager.free_request(retiring);
    const int replacement = manager.add_request();
    expect(replacement >= 0, "replacement request fits after retirement");
    const int reused_slot = manager.append_token(replacement);
    expect(reused_slot == retired_first_slot, "replacement uses the retired request's block");
    // The second slot still holds the retired request's high-scoring key and value.
    cache.write({reused_slot}, replacement_history.keys, replacement_history.values);

    const std::vector<int> sequence_lengths{manager.seq_len(continuing), manager.seq_len(replacement)};
    expect(sequence_lengths == std::vector<int>({3, 1}), "request lengths after block reuse");
    expect(manager.block_table(continuing).size() == 2 && manager.block_table(replacement).size() == 1,
           "the continuing request keeps both blocks and the replacement uses one");
    const std::vector<float> queries{1.0f, 1.0f};
    const auto tables = pack_block_tables(manager, {continuing, replacement}, blocks_per_request);
    const auto actual = cache.attend(queries, tables, sequence_lengths, blocks_per_request);
    const auto expected = reference_attention(queries, {continuing_history, replacement_history},
                                              sequence_lengths, num_heads, head_dim);

    return test::expect_close("paged attention after block reuse", actual, expected);
}

bool test_attention_reuses_a_cached_prefix() {
    constexpr int num_blocks = 2;
    constexpr int block_size = 2;
    constexpr int blocks_per_request = 2;
    constexpr int num_heads = 1;
    constexpr int head_dim = 1;
    BlockManager manager(num_blocks, block_size);
    PagedCache cache(num_blocks, block_size, num_heads, head_dim, block_size);
    const TokenHistory history{{0.0f, 1.0f, 2.0f}, {1.0f, 4.0f, 9.0f}};

    const std::vector<int> prefix{10, 20};
    const int source = manager.add_request(prefix);
    cache.write({manager.append_token(source), manager.append_token(source)},
                {history.keys[0], history.keys[1]}, {history.values[0], history.values[1]});
    const int cached_block = manager.block_table(source).front();
    manager.cache_ready_prefix(source, prefix);
    manager.free_request(source);

    const int hit = manager.add_request({10, 20, 99});
    expect(hit >= 0 && manager.seq_len(hit) == block_size, "the new request starts after the cached prefix");
    expect(manager.block_table(hit) == std::vector<int>{cached_block}, "the new request uses the original KV block");
    cache.write({manager.append_token(hit)}, {history.keys.back()}, {history.values.back()});

    const std::vector<float> queries{1.0f};
    const std::vector<int> sequence_lengths{manager.seq_len(hit)};
    const auto tables = pack_block_tables(manager, {hit}, blocks_per_request);
    const auto actual = cache.attend(queries, tables, sequence_lengths, blocks_per_request);
    const auto expected = reference_attention(queries, {history}, sequence_lengths, num_heads, head_dim);
    return test::expect_close("paged attention with a cached prefix", actual, expected);
}

} // namespace

int main() {
    const bool interleaved_ok = test_interleaved_blocks();
    const bool reuse_ok = test_block_reuse();
    const bool prefix_ok = test_attention_reuses_a_cached_prefix();
    return interleaved_ok && reuse_ok && prefix_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
