#pragma once

#include <cstddef>
#include <vector>

/**
 * Manages the physical blocks of a KV cache.
 */
class BlockManager {
public:
    BlockManager(int num_blocks, int block_size);

    // Reserves the first block and returns a new request ID, or -1 if the pool is full.
    int add_request();
    int add_request_with_shared_prefix(int source_requeust_id, int shared_block_count);

    // Returns the physical token slot, or -1 if the request needs a block and the pool is full.
    // Operations on unknown or freed request IDs throw std::out_of_range.
    int append_token(int req);

    void free_request(int req);

    int seq_len(int req) const;

    const std::vector<int> &block_table(int req) const;

    int num_free_blocks() const;

private:
    struct Request {
        std::vector<int> blocks; // Empty only after the request has been freed.
        int length = 0;
    };
    std::size_t active_request_index(int req) const;

    int block_size;
    std::vector<int> free_blocks;
    std::vector<Request> requests; // Indexed by request ID.

    int next_request_id() const;

    std::vector<int> block_reference_counts;
    void retain_block(int block_id);
    void release_block(int block_id);
};


