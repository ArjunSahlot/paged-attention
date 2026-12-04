#include "block_manager.hpp"
#include "test_support.hpp"

#include <stdexcept>

using test::expect;

static void test_allocation_and_growth() {
    constexpr int num_blocks = 3;
    constexpr int block_size = 2;
    BlockManager manager(num_blocks, block_size);
    const int growing_request = manager.add_request();
    const int neighboring_request = manager.add_request();
    expect(growing_request == 0 && neighboring_request == 1, "request IDs increase");
    expect(manager.num_free_blocks() == 1, "each new request reserves one block");
    expect(manager.seq_len(growing_request) == 0, "a new request has zero tokens");
    expect(manager.block_table(growing_request) == std::vector<int>{0}, "a new request owns its initial block");

    expect(manager.append_token(growing_request) == 0, "the first token uses the reserved block");
    expect(manager.append_token(growing_request) == 1, "the next token fills the reserved block");
    expect(manager.num_free_blocks() == 1, "appending within a block leaves the free list alone");
    expect(manager.append_token(growing_request) == 4, "a boundary append uses a noncontiguous block");
    expect(manager.block_table(growing_request) == std::vector<int>({0, 2}), "blocks remain in logical order");

    std::puts("ok   block allocation and growth");
}

static void test_retry_after_pool_exhaustion() {
    constexpr int num_blocks = 2;
    constexpr int block_size = 2;
    BlockManager manager(num_blocks, block_size);
    const int growing_request = manager.add_request();
    const int empty_request = manager.add_request();

    expect(manager.add_request() == -1, "admission fails when the pool is full");
    expect(manager.append_token(growing_request) == 0, "the full pool still allows writes to owned blocks");
    expect(manager.append_token(growing_request) == 1, "the growing request fills its block");
    const auto blocks_before_failure = manager.block_table(growing_request);
    const int length_before_failure = manager.seq_len(growing_request);

    expect(manager.append_token(growing_request) == -1, "a boundary append fails when the pool is full");
    expect(manager.seq_len(growing_request) == length_before_failure, "a failed append preserves sequence length");
    expect(manager.block_table(growing_request) == blocks_before_failure, "a failed append preserves the block table");

    manager.free_request(empty_request);
    const int replacement_request = manager.add_request();
    expect(replacement_request == 2, "replacement gets the next unused ID after failed admission and release");
    expect(manager.append_token(replacement_request) == 2, "freeing an empty request recycles its block");

    manager.free_request(replacement_request);
    expect(manager.append_token(growing_request) == 2, "retrying a boundary append uses the freed block");
    manager.free_request(growing_request);
    expect(manager.num_free_blocks() == num_blocks, "freeing the grown request recovers all of its blocks");

    std::puts("ok   retry after block pool exhaustion");
}

static void test_freed_request_id_is_rejected() {
    constexpr int num_blocks = 1;
    constexpr int block_size = 1;
    BlockManager manager(num_blocks, block_size);
    const int retired_request = manager.add_request();
    manager.free_request(retired_request);
    const int replacement_request = manager.add_request();
    expect(replacement_request >= 0, "a replacement can claim the retired request's block");

    bool rejected = false;
    try {
        manager.append_token(retired_request);
    } catch (const std::out_of_range &) {
        rejected = true;
    }
    expect(rejected, "a stale ID cannot append to a reused block");

    std::puts("ok   freed request ID is rejected");
}

int main() {
    test_allocation_and_growth();
    test_retry_after_pool_exhaustion();
    test_freed_request_id_is_rejected();
    return EXIT_SUCCESS;
}
