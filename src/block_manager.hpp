#pragma once

#include <cstddef>
#include <vector>

/**
 * Manages the physical blocks of a KV cache.
 */
class BlockManager {
public:
    BlockManager(int num_blocks, int tokens_per_block);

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
    static constexpr int no_block = -1;

    struct Block {
        int reference_count = 0;
        int previous_free = no_block;
        int next_free = no_block;
    };

    struct Request {
        std::vector<int> blocks; // Empty only after the request has been freed.
        int length = 0;
    };

    int next_request_id() const;
    std::size_t active_request_index(int req) const;

    Block &block_metadata(int block_id) noexcept;
    void enqueue_free_block(int block_id) noexcept;
    void unlink_free_block(int block_id) noexcept;
    void retain_block(int block_id) noexcept;
    void release_block(int block_id) noexcept;

    int block_size;
    std::vector<Block> block_pool; // Indexed by physical block ID.
    int free_block_head = no_block;
    int free_block_tail = no_block;
    int free_block_count = 0;
    std::vector<Request> requests; // Indexed by request ID.
};


