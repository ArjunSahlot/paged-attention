#include "block_manager.hpp"

#include <limits>
#include <stdexcept>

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
    retain_block(new_block_id);

    return request_id;
}

int BlockManager::add_request_with_shared_prefix(int source_requeust_id, int shared_block_count) {
    const auto original_request = requests[active_request_index(source_requeust_id)];
    const auto original_blocks = original_request.blocks;

    const auto original_full_blocks = original_request.length / block_size;

    if (shared_block_count < 1 || shared_block_count > original_full_blocks) {
        throw std::invalid_argument("Invalid requested shared block count");
    }

    const std::vector subset(original_blocks.begin(), original_blocks.begin() + shared_block_count);

    const auto request_id = next_request_id();
    const Request request{
        subset,
        shared_block_count * block_size
    };

    requests.push_back(request);
    for (const auto block_id: subset) retain_block(block_id);

    return request_id;
}

int BlockManager::append_token(int req) {
    Request &request = requests[active_request_index(req)];
    const int offset = request.length % block_size;

    if (request.length > 0 && offset == 0) {
        if (free_block_head == no_block) return -1;

        const int new_block_id = free_block_head;

        request.blocks.push_back(new_block_id);
        retain_block(new_block_id);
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
