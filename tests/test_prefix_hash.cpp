#include "prefix_hash.hpp"
#include "test_support.hpp"

#include <array>

using prefix_cache::BlockHash;
using prefix_cache::hash_block;
using test::expect;

static void test_empty_prefix_hash_matches_sha256() {
    const BlockHash empty_prefix{};
    const BlockHash expected_sha256{
        0x66, 0x68, 0x7a, 0xad, 0xf8, 0x62, 0xbd, 0x77,
        0x6c, 0x8f, 0xc1, 0x8b, 0x8e, 0x9f, 0x8e, 0x20,
        0x08, 0x97, 0x14, 0x85, 0x6e, 0xe2, 0x33, 0xb3,
        0x90, 0x2a, 0x59, 0x1d, 0x0d, 0x5f, 0x29, 0x25
    };

    expect(hash_block(empty_prefix, nullptr, 0) == expected_sha256, "empty prefix matches the SHA-256 test vector");
    std::puts("ok   block hash matches SHA-256");
}

static void test_block_hash_includes_prefix_and_token_order() {
    const std::array<int, 2> first_prefix{10, 20};
    const std::array<int, 2> second_prefix{50, 60};
    const std::array<int, 2> tokens{30, 40};
    const std::array<int, 2> reversed_tokens{40, 30};
    const std::array<int, 2> higher_token_id{30 + 256, 40};
    const auto first_hash = hash_block({}, first_prefix.data(), first_prefix.size());
    const auto second_hash = hash_block({}, second_prefix.data(), second_prefix.size());
    const auto hash = hash_block(first_hash, tokens.data(), tokens.size());

    expect(hash != hash_block(second_hash, tokens.data(), tokens.size()), "earlier tokens affect the block hash");
    expect(hash != hash_block(first_hash, reversed_tokens.data(), reversed_tokens.size()),
           "token order affects the block hash");
    expect(hash != hash_block(first_hash, higher_token_id.data(), higher_token_id.size()),
           "all bytes of each token ID affect the block hash");
    std::puts("ok   block hash includes prefix and token order");
}

int main() {
    test_empty_prefix_hash_matches_sha256();
    test_block_hash_includes_prefix_and_token_order();
    return EXIT_SUCCESS;
}
