#pragma once

#include "prefix_hash.hpp"

#include <cstddef>
#include <optional>
#include <unordered_map>
#include <vector>

/**
 * Manages the physical blocks of a KV cache.
 */
class BlockManager {
public:
    BlockManager(int num_blocks, int tokens_per_block);

    // Reserves the first block and returns a new request ID, or -1 if the pool is full.
    int add_request();
    int add_request(const std::vector<int> &prompt_tokens);
    int add_request_with_shared_prefix(int source_request_id, int shared_block_count);
    void cache_ready_prefix(int req, const std::vector<int> &token_ids);

    // Returns the physical token slot, or -1 if the request needs a block and the pool is full.
    // Operations on unknown or freed request IDs throw std::out_of_range.
    int append_token(int req);

    void free_request(int req);

    int seq_len(int req) const;

    const std::vector<int> &block_table(int req) const;

    int num_free_blocks() const;

private:
    static constexpr int no_block = -1;

    struct BlockHashHasher {
        std::size_t operator()(const prefix_cache::BlockHash &hash) const noexcept;
    };

    struct Block {
        int reference_count = 0;
        int previous_free = no_block;
        int next_free = no_block;
        std::optional<prefix_cache::BlockHash> cached_hash;
    };

    struct Request {
        std::vector<int> blocks; // Empty only after the request has been freed.
        int length = 0;
    };

    int next_request_id() const;
    std::size_t active_request_index(int req) const;
    int add_request_with_blocks(std::vector<int> blocks);

    std::vector<int> find_cached_prefix(const std::vector<int> &prompt_tokens) const;
    prefix_cache::BlockHash hash_prefix_block(const prefix_cache::BlockHash &previous_hash,
                                            const std::vector<int> &token_ids, std::size_t block_index) const;
    void cache_block(int block_id, const prefix_cache::BlockHash &hash);
    void evict_cached_block(int block_id) noexcept;

    Block &block_metadata(int block_id) noexcept;
    void enqueue_free_block(int block_id) noexcept;
    void unlink_free_block(int block_id) noexcept;
    void claim_fresh_block(int block_id) noexcept;
    void retain_block(int block_id) noexcept;
    void release_block(int block_id) noexcept;

    int block_size;
    std::vector<Block> block_pool; // Indexed by physical block ID.
    int free_block_head = no_block;
    int free_block_tail = no_block;
    int free_block_count = 0;
    std::vector<Request> requests; // Indexed by request ID.
    std::unordered_multimap<prefix_cache::BlockHash, int, BlockHashHasher> cached_blocks;
};


