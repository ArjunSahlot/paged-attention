#include "attention_cpu.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <random>

static bool test_hand_calculated_attention() {
    constexpr int num_tokens = 3;
    constexpr int num_heads = 1;
    constexpr int head_dim = 4;
    const float query[] = {1, 1, 0, 0};
    const float keys[] = {
        1, 1, 0, 0,
        0, 0, 1, 1,
        1, 0, 0, 0
    };
    const float values[] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0
    };
    // The one-hot values place softmax([1, 0, 0.5]) in the first three outputs.
    const std::vector<float> expected{0.506480f, 0.186324f, 0.307196f, 0.0f};
    std::vector<float> output(head_dim);

    attention_cpu(query, keys, values, output.data(), num_tokens, num_heads, head_dim);

    return test::expect_close("hand-calculated attention", output, expected);
}

static bool test_softmax_with_large_scores() {
    constexpr int num_tokens = 20;
    constexpr int num_heads = 2;
    constexpr int head_dim = 64;
    constexpr int elements_per_token = num_heads * head_dim;
    constexpr int dominant_token = 7;
    constexpr int dominant_offset = dominant_token * elements_per_token;
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    const auto random_value = [&] { return distribution(rng); };
    std::vector<float> query(elements_per_token);
    std::vector<float> keys(num_tokens * elements_per_token);
    std::vector<float> values(keys.size());
    std::generate(query.begin(), query.end(), random_value);
    std::generate(keys.begin(), keys.end(), random_value);
    std::generate(values.begin(), values.end(), random_value);

    // The dominant score would overflow exp() without subtracting the maximum first.
    std::transform(query.begin(), query.end(), keys.begin() + dominant_offset,
                   [](float value) { return 100.0f * value; });
    const auto dominant_value = values.begin() + dominant_offset;
    const std::vector<float> expected(dominant_value, dominant_value + elements_per_token);
    std::vector<float> output(elements_per_token);

    attention_cpu(query.data(), keys.data(), values.data(), output.data(), num_tokens, num_heads, head_dim);

    return test::expect_close("softmax with large scores", output, expected);
}

int main() {
    const bool hand_calculation_ok = test_hand_calculated_attention();
    const bool large_scores_ok = test_softmax_with_large_scores();
    return hand_calculation_ok && large_scores_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
