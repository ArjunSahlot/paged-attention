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

static int add_request_with_tokens(BlockManager &manager, int token_count) {
    const int request = manager.add_request();
    expect(request >= 0, "test request fits in the pool");
    for (int token = 0; token < token_count; ++token) {
        expect(manager.append_token(request) >= 0, "test token fits in the pool");
    }
    return request;
}

static void test_releases_join_the_back_of_the_free_queue() {
    BlockManager manager(4, 1);
    const int retired = add_request_with_tokens(manager, 1);
    const int growing = add_request_with_tokens(manager, 1);
    const int retired_block = manager.block_table(retired).front();
    manager.free_request(retired);

    expect(manager.append_token(growing) == 2, "growth takes the first block already in the free queue");
    const int next = add_request_with_tokens(manager, 1);
    expect(manager.block_table(next).front() == 3, "admission takes the next block already in the free queue");
    const int replacement = add_request_with_tokens(manager, 1);
    expect(manager.block_table(replacement).front() == retired_block, "the recently released block is reused last");

    std::puts("ok   releases join the back of the free queue");
}

static void test_shared_blocks_survive_until_last_owner() {
    constexpr int num_blocks = 2;
    constexpr int block_size = 2;
    BlockManager manager(num_blocks, block_size);
    const int source = add_request_with_tokens(manager, num_blocks * block_size);

    expect(manager.num_free_blocks() == 0, "the source fills the entire pool");
    const int full_prefix = manager.add_request_with_shared_prefix(source, num_blocks);
    const int short_prefix = manager.add_request_with_shared_prefix(full_prefix, 1);
    expect(manager.block_table(full_prefix) == manager.block_table(source),
           "shared admission reuses the source blocks even when the pool is full");

    manager.free_request(source);
    expect(manager.num_free_blocks() == 0, "the full-prefix request still owns both blocks");
    manager.free_request(full_prefix);
    expect(manager.num_free_blocks() == 1, "the short-prefix request still owns the first block");
    manager.free_request(short_prefix);
    expect(manager.num_free_blocks() == num_blocks, "the last owner returns the first block");

    std::puts("ok   shared blocks survive until the last owner");
}

static void test_shared_request_appends_to_a_private_block() {
    constexpr int block_size = 2;
    BlockManager manager(3, block_size);
    const int source = add_request_with_tokens(manager, block_size + 1);
    const auto source_blocks = manager.block_table(source);

    const int shared = manager.add_request_with_shared_prefix(source, 1);
    expect(manager.block_table(shared) == std::vector<int>{source_blocks.front()},
           "the shared request starts with only the requested prefix");
    expect(manager.seq_len(shared) == block_size, "the shared request starts with one full block of tokens");

    const int source_slot = manager.append_token(source);
    const int shared_slot = manager.append_token(shared);
    expect(source_slot >= 0 && source_slot / block_size == source_blocks.back(),
           "the source continues in its own partial block");
    expect(shared_slot >= 0 && shared_slot % block_size == 0, "the shared request starts at a block boundary");
    expect(shared_slot / block_size != source_blocks.front() && shared_slot / block_size != source_blocks.back(),
           "the shared request gets its own block for the suffix");

    std::puts("ok   shared request appends to a private block");
}

static void test_invalid_shared_prefix_counts_are_rejected() {
    constexpr int block_size = 2;
    BlockManager manager(2, block_size);
    const int source = add_request_with_tokens(manager, block_size + 1);

    for (const int invalid_count : {-1, 0, 2}) {
        bool rejected = false;
        try {
            manager.add_request_with_shared_prefix(source, invalid_count);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        expect(rejected, "sharing requires a positive count of full blocks");
    }

    const int shared = manager.add_request_with_shared_prefix(source, 1);
    expect(shared == source + 1, "invalid shared admission leaves the next request ID available");

    std::puts("ok   invalid shared prefix counts are rejected");
}

static void test_cached_prefix_outlives_its_source_request() {
    BlockManager manager(4, 2);
    const std::vector<int> prompt{10, 20, 30, 40};
    const int source = add_request_with_tokens(manager, 4);
    const auto cached_blocks = manager.block_table(source);
    const int last_to_release = add_request_with_tokens(manager, 1);
    const int last_free_block = manager.block_table(last_to_release).front();
    manager.cache_ready_prefix(source, prompt);
    manager.free_request(source);
    manager.free_request(last_to_release);
    expect(manager.num_free_blocks() == 4, "idle cached blocks count as available capacity");

    const int hit = manager.add_request(prompt);
    expect(manager.block_table(hit) == cached_blocks, "the new request reuses both cached blocks in order");
    expect(manager.seq_len(hit) == 4, "the new request starts with four cached tokens");
    expect(manager.num_free_blocks() == 2, "a hit removes its blocks from the free queue");
    const int first_fresh = add_request_with_tokens(manager, 1);
    const int second_fresh = add_request_with_tokens(manager, 1);
    expect(manager.block_table(second_fresh).front() == last_free_block,
           "removing cache hits from the middle preserves free queue order");

    manager.free_request(hit);
    manager.free_request(first_fresh);
    manager.free_request(second_fresh);
    expect(manager.num_free_blocks() == 4, "releasing requests makes every block available again");
    std::puts("ok   cached prefix outlives its source request");
}

static void test_prefix_lookup_stops_at_the_first_unmatched_block() {
    BlockManager manager(5, 2);
    const int different_prefix = add_request_with_tokens(manager, 4);
    manager.cache_ready_prefix(different_prefix, {10, 20, 30, 40});
    const int source = add_request_with_tokens(manager, 3);
    manager.cache_ready_prefix(source, {50, 60, 30});

    const int hit = manager.add_request({50, 60, 30, 40});
    expect(manager.seq_len(hit) == 2, "only the full block with matching prefix context is reusable");
    expect(manager.block_table(hit) == std::vector<int>{manager.block_table(source).front()},
           "reuse stops before the source's partial block");
    std::puts("ok   prefix lookup stops at the first unmatched block");
}

static void test_fresh_allocation_evicts_cached_blocks() {
    BlockManager manager(3, 1);
    const int growth_victim = add_request_with_tokens(manager, 1);
    const int admission_victim = add_request_with_tokens(manager, 1);
    manager.cache_ready_prefix(growth_victim, {10});
    manager.cache_ready_prefix(admission_victim, {20});
    manager.free_request(growth_victim);
    manager.free_request(admission_victim);

    const int growing = add_request_with_tokens(manager, 1);
    expect(manager.append_token(growing) == 0, "growing request reclaims the first cached block");
    const int fresh = manager.add_request({10});
    expect(fresh >= 0 && manager.seq_len(fresh) == 0, "lookup misses the block reclaimed by growth");
    expect(manager.add_request({20}) == -1, "lookup misses the block reclaimed by admission");
    std::puts("ok   fresh allocation evicts cached blocks");
}

static void test_evicting_one_copy_keeps_the_other_cached() {
    BlockManager manager(2, 1);
    const int first = add_request_with_tokens(manager, 1);
    const int second = add_request_with_tokens(manager, 1);
    manager.cache_ready_prefix(first, {10});
    manager.cache_ready_prefix(second, {10});
    manager.free_request(first);
    expect(manager.add_request() >= 0, "fresh admission reclaims the first copy");

    const int hit = manager.add_request({10});
    expect(manager.block_table(hit) == manager.block_table(second), "lookup still finds the remaining copy");
    std::puts("ok   evicting one copy keeps the other cached");
}

int main() {
    test_allocation_and_growth();
    test_retry_after_pool_exhaustion();
    test_freed_request_id_is_rejected();
    test_releases_join_the_back_of_the_free_queue();
    test_shared_blocks_survive_until_last_owner();
    test_shared_request_appends_to_a_private_block();
    test_invalid_shared_prefix_counts_are_rejected();
    test_cached_prefix_outlives_its_source_request();
    test_prefix_lookup_stops_at_the_first_unmatched_block();
    test_fresh_allocation_evicts_cached_blocks();
    test_evicting_one_copy_keeps_the_other_cached();
    return EXIT_SUCCESS;
}
