#include "block_manager.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

std::size_t BlockManager::BlockHashHasher::operator()(const prefix_cache::BlockHash &hash) const noexcept {
    std::size_t bucket_hash;
    std::memcpy(&bucket_hash, hash.data(), sizeof(bucket_hash));
    return bucket_hash;
}

BlockManager::BlockManager(int num_blocks, int tokens_per_block) : block_size(tokens_per_block) {
    if (num_blocks < 0 || tokens_per_block <= 0 || num_blocks > std::numeric_limits<int>::max() / tokens_per_block) {
        throw std::invalid_argument("Block pool dimensions must fit in int token slots");
    }

    block_pool.resize(static_cast<std::size_t>(num_blocks));
    for (int block_id = 0; block_id < num_blocks; ++block_id) {
        enqueue_free_block(block_id);
    }
}

BlockManager::Block &BlockManager::block_metadata(int block_id) noexcept {
    return block_pool[static_cast<std::size_t>(block_id)];
}

void BlockManager::enqueue_free_block(int block_id) noexcept {
    Block &block = block_metadata(block_id);
    block.previous_free = free_block_tail;
    block.next_free = no_block;

    if (free_block_tail == no_block) {
        free_block_head = block_id;
    } else {
        block_metadata(free_block_tail).next_free = block_id;
    }
    free_block_tail = block_id;
    ++free_block_count;
}

void BlockManager::unlink_free_block(int block_id) noexcept {
    Block &block = block_metadata(block_id);
    const int previous = block.previous_free;
    const int next = block.next_free;

    if (previous == no_block) {
        free_block_head = next;
    } else {
        block_metadata(previous).next_free = next;
    }
    if (next == no_block) {
        free_block_tail = previous;
    } else {
        block_metadata(next).previous_free = previous;
    }

    block.previous_free = no_block;
    block.next_free = no_block;
    --free_block_count;
}

void BlockManager::claim_fresh_block(int block_id) noexcept {
    evict_cached_block(block_id);
    retain_block(block_id);
}

void BlockManager::retain_block(int block_id) noexcept {
    Block &block = block_metadata(block_id);
    if (block.reference_count == 0) {
        unlink_free_block(block_id);
    }
    ++block.reference_count;
}

void BlockManager::release_block(int block_id) noexcept {
    Block &block = block_metadata(block_id);
    --block.reference_count;
    if (block.reference_count == 0) {
        enqueue_free_block(block_id);
    }
}

int BlockManager::next_request_id() const {
    constexpr auto max_request_count = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (requests.size() >= max_request_count) {
        throw std::overflow_error("Request IDs exhausted");
    }
    return static_cast<int>(requests.size());
}

int BlockManager::add_request() {
    if (free_block_head == no_block) {
        return -1;
    }

    const auto request_id = next_request_id();
    const int new_block_id = free_block_head;

    const std::vector first_block{new_block_id};
    const Request request{first_block, 0};

    requests.push_back(request);
    claim_fresh_block(new_block_id);

    return request_id;
}

int BlockManager::add_request(const std::vector<int> &prompt_tokens) {
    auto matched_blocks = find_cached_prefix(prompt_tokens);
    if (matched_blocks.empty()) {
        return add_request();
    }
    return add_request_with_blocks(std::move(matched_blocks));
}

std::vector<int> BlockManager::find_cached_prefix(const std::vector<int> &prompt_tokens) const {
    if (cached_blocks.empty()) {
        return {};
    }

    const auto tokens_per_block = static_cast<std::size_t>(block_size);
    const auto full_blocks = std::min(prompt_tokens.size() / tokens_per_block, block_pool.size());
    std::vector<int> matched_blocks;
    prefix_cache::BlockHash hash{};
    for (std::size_t block_index = 0; block_index < full_blocks; ++block_index) {
        hash = hash_prefix_block(hash, prompt_tokens, block_index);
        const auto hit = cached_blocks.find(hash);
        if (hit == cached_blocks.end()) {
            break;
        }
        matched_blocks.push_back(hit->second);
    }
    return matched_blocks;
}

int BlockManager::add_request_with_shared_prefix(int source_request_id, int shared_block_count) {
    const auto &original_request = requests[active_request_index(source_request_id)];
    const auto original_full_blocks = original_request.length / block_size;

    if (shared_block_count < 1 || shared_block_count > original_full_blocks) {
        throw std::invalid_argument("Invalid requested shared block count");
    }

    const auto first = original_request.blocks.begin();
    return add_request_with_blocks(std::vector<int>(first, first + shared_block_count));
}

int BlockManager::add_request_with_blocks(std::vector<int> blocks) {
    const auto request_id = next_request_id();
    const int length = static_cast<int>(blocks.size()) * block_size;
    requests.push_back({std::move(blocks), length});
    for (int block_id : requests.back().blocks) {
        retain_block(block_id);
    }
    return request_id;
}

void BlockManager::cache_ready_prefix(int req, const std::vector<int> &token_ids) {
    const auto &request = requests[active_request_index(req)];
    if (token_ids.size() > static_cast<std::size_t>(request.length)) {
        throw std::invalid_argument("Cannot cache tokens beyond the request length");
    }

    const auto tokens_per_block = static_cast<std::size_t>(block_size);
    const auto full_blocks = token_ids.size() / tokens_per_block;
    prefix_cache::BlockHash hash{};
    for (std::size_t block_index = 0; block_index < full_blocks; ++block_index) {
        hash = hash_prefix_block(hash, token_ids, block_index);
        cache_block(request.blocks[block_index], hash);
    }
}

prefix_cache::BlockHash BlockManager::hash_prefix_block(const prefix_cache::BlockHash &previous_hash,
                                                      const std::vector<int> &token_ids,
                                                      std::size_t block_index) const {
    const auto tokens_per_block = static_cast<std::size_t>(block_size);
    const auto *block_tokens = token_ids.data() + block_index * tokens_per_block;
    return prefix_cache::hash_block(previous_hash, block_tokens, tokens_per_block);
}

void BlockManager::cache_block(int block_id, const prefix_cache::BlockHash &hash) {
    auto &cached_hash = block_metadata(block_id).cached_hash;
    if (cached_hash) {
        if (*cached_hash != hash) {
            throw std::invalid_argument("Token IDs do not match the cached prefix");
        }
        return;
    }

    cached_blocks.emplace(hash, block_id);
    cached_hash = hash;
}

void BlockManager::evict_cached_block(int block_id) noexcept {
    auto &cached_hash = block_metadata(block_id).cached_hash;
    if (!cached_hash) {
        return;
    }

    const auto [first, last] = cached_blocks.equal_range(*cached_hash);
    for (auto entry = first; entry != last; ++entry) {
        if (entry->second == block_id) {
            cached_blocks.erase(entry);
            break;
        }
    }
    cached_hash.reset();
}

int BlockManager::append_token(int req) {
    Request &request = requests[active_request_index(req)];
    const int offset = request.length % block_size;

    if (request.length > 0 && offset == 0) {
        if (free_block_head == no_block) return -1;

        const int new_block_id = free_block_head;

        request.blocks.push_back(new_block_id);
        claim_fresh_block(new_block_id);
    }

    const int slot = request.blocks.back() * block_size + offset;
    ++request.length;
    return slot;
}

void BlockManager::free_request(int req) {
    Request &request = requests[active_request_index(req)];

    for (auto i = request.blocks.rbegin(); i != request.blocks.rend(); ++i) release_block(*i);

    request = Request{};
}

int BlockManager::seq_len(int req) const {
    return requests[active_request_index(req)].length;
}

const std::vector<int> &BlockManager::block_table(int req) const {
    return requests[active_request_index(req)].blocks;
}

int BlockManager::num_free_blocks() const {
    return free_block_count;
}

std::size_t BlockManager::active_request_index(int req) const {
    const auto index = static_cast<std::size_t>(req);
    if (index >= requests.size() || requests[index].blocks.empty()) {
        throw std::out_of_range("Unknown or freed request ID");
    }
    return index;
}
