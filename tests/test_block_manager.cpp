#include "block_manager.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

static void expect(bool condition, const char *message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    BlockManager manager(3, 2);
    const int first = manager.add_request();
    const int second = manager.add_request();
    expect(first == 0 && second == 1, "request IDs increase");
    expect(manager.num_free_blocks() == 1, "each new request reserves one block");
    expect(manager.seq_len(first) == 0, "a new request has zero tokens");
    expect(manager.block_table(first) == std::vector<int>{0}, "the first request owns its initial block");

    expect(manager.append_token(first) == 0, "the first token uses the reserved block");
    expect(manager.append_token(first) == 1, "the second token fills the reserved block");
    expect(manager.num_free_blocks() == 1, "appending within a block leaves the free list alone");
    expect(manager.append_token(first) == 4, "a boundary append uses a noncontiguous block");
    expect(manager.block_table(first) == std::vector<int>({0, 2}), "blocks remain in logical order");

    expect(manager.add_request() == -1, "adding a request fails when the pool is full");
    expect(manager.append_token(first) == 5, "space in an owned block remains usable in a full pool");
    expect(manager.append_token(first) == -1, "a boundary append fails when the pool is full");
    expect(manager.seq_len(first) == 4 && manager.block_table(first) == std::vector<int>({0, 2}),
           "a failed append preserves the sequence length and block table");

    manager.free_request(second);
    const int third = manager.add_request();
    expect(third == 2, "a failed admission and a freed request do not consume or recycle IDs");
    expect(manager.append_token(third) == 2, "freeing an empty request recycles its block");

    bool rejected_freed_request = false;
    try {
        manager.append_token(second);
    } catch (const std::out_of_range &) {
        rejected_freed_request = true;
    }
    expect(rejected_freed_request, "a stale ID cannot append to a reused block");

    manager.free_request(third);
    expect(manager.append_token(first) == 2, "retrying a boundary append uses the newly freed block");
    manager.free_request(first);
    expect(manager.num_free_blocks() == 3, "all blocks are recovered");
    std::puts("ok   block manager");
}
