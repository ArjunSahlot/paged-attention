#include "attention_cpu.hpp"
#include "attention_gpu.hpp"
#include "cuda_test_support.cuh"
#include "paged_attention.hpp"

#include <algorithm>
#include <numeric>
#include <random>

using test::DeviceBuffer;

static bool test_contiguous_attention() {
    constexpr int num_heads = 4;
    constexpr int head_dim = 64;
    constexpr int cache_capacity = 300;
    constexpr std::size_t elements_per_token = num_heads * head_dim;
    constexpr std::size_t elements_per_cache = cache_capacity * elements_per_token;
    const std::vector<int> sequence_lengths{1, 300, 129, 77, 256};

    std::mt19937 rng(0);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<float> queries(sequence_lengths.size() * elements_per_token);
    // NaNs in unused cache positions make a read past a request's length fail the comparison.
    std::vector<float> keys(sequence_lengths.size() * elements_per_cache, NAN);
    std::vector<float> values(keys.size(), NAN);
    for (float &query : queries) query = distribution(rng);
    for (std::size_t request = 0; request < sequence_lengths.size(); ++request) {
        const std::size_t cache_start = request * elements_per_cache;
        const std::size_t valid_elements = static_cast<std::size_t>(sequence_lengths[request]) * elements_per_token;
        for (std::size_t element = cache_start; element < cache_start + valid_elements; ++element) {
            keys[element] = distribution(rng);
            values[element] = distribution(rng);
        }
    }

    const DeviceBuffer<float> device_queries(queries);
    const DeviceBuffer<float> device_keys(keys);
    const DeviceBuffer<float> device_values(values);
    const DeviceBuffer<int> device_lengths(sequence_lengths);
    DeviceBuffer<float> device_output(queries.size());
    attention_gpu(device_queries.data(), device_keys.data(), device_values.data(), device_lengths.data(),
                  device_output.data(), static_cast<int>(sequence_lengths.size()), cache_capacity, num_heads, head_dim);
    test::finish_kernel("contiguous attention");

    std::vector<float> expected(queries.size());
    for (std::size_t request = 0; request < sequence_lengths.size(); ++request) {
        const std::size_t query_start = request * elements_per_token;
        const std::size_t cache_start = request * elements_per_cache;
        attention_cpu(queries.data() + query_start, keys.data() + cache_start, values.data() + cache_start,
                      expected.data() + query_start, sequence_lengths[request], num_heads, head_dim);
    }

    return test::expect_close("contiguous GPU attention matches CPU", device_output.download(), expected);
}

static bool test_write_kv_to_shuffled_slots(int num_heads, int head_dim) {
    constexpr int first_slot = 3;
    constexpr int second_slot = 1;
    constexpr int pool_slots = 4;
    const std::vector<int> slots{first_slot, second_slot};
    const std::size_t elements_per_token = static_cast<std::size_t>(num_heads) * head_dim;
    std::vector<float> new_keys(slots.size() * elements_per_token);
    std::vector<float> new_values(new_keys.size());
    std::iota(new_keys.begin(), new_keys.end(), 10.0f);
    std::iota(new_values.begin(), new_values.end(), 1000.0f);

    const std::vector<float> empty_pool(pool_slots * elements_per_token, -1.0f);
    const auto expected_pool = [&](const std::vector<float> &batch) {
        auto expected = empty_pool;
        std::copy_n(batch.data(), elements_per_token, expected.data() + first_slot * elements_per_token);
        std::copy_n(batch.data() + elements_per_token, elements_per_token,
                    expected.data() + second_slot * elements_per_token);
        return expected;
    };
    const auto expected_keys = expected_pool(new_keys);
    const auto expected_values = expected_pool(new_values);

    const DeviceBuffer<float> device_new_keys(new_keys);
    const DeviceBuffer<float> device_new_values(new_values);
    const DeviceBuffer<int> device_slots(slots);
    DeviceBuffer<float> key_pool(empty_pool);
    DeviceBuffer<float> value_pool(empty_pool);
    write_kv_gpu(device_new_keys.data(), device_new_values.data(), device_slots.data(),
                 key_pool.data(), value_pool.data(), static_cast<int>(slots.size()), num_heads, head_dim);
    test::finish_kernel("paged KV writes");

    const auto actual_keys = key_pool.download();
    const auto actual_values = value_pool.download();
    for (std::size_t index = 0; index < empty_pool.size(); ++index) {
        if (actual_keys[index] != expected_keys[index] || actual_values[index] != expected_values[index]) {
            std::fprintf(stderr, "FAIL KV writes (%zu floats per token): pool element %zu, "
                                 "K %g expected %g, V %g expected %g\n",
                         elements_per_token, index, actual_keys[index], expected_keys[index],
                         actual_values[index], expected_values[index]);
            return false;
        }
    }

    std::printf("ok   KV writes to shuffled slots (%zu floats per token)\n", elements_per_token);
    return true;
}

int main() {
    const bool attention_ok = test_contiguous_attention();
    const bool small_write_ok = test_write_kv_to_shuffled_slots(1, 2);
    const bool strided_write_ok = test_write_kv_to_shuffled_slots(3, 43);
    return attention_ok && small_write_ok && strided_write_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
