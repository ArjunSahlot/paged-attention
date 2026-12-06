#include "block_manager.hpp"

#include <limits>
#include <stdexcept>

BlockManager::BlockManager(int num_blocks, int block_size) : block_size(block_size) {
    if (num_blocks < 0 || block_size <= 0 || num_blocks > std::numeric_limits<int>::max() / block_size) {
        throw std::invalid_argument("Block pool dimensions must fit in int token slots");
    }

    const auto block_count = static_cast<std::size_t>(num_blocks);

    free_blocks.reserve(block_count);
    for (int block = num_blocks; block > 0; --block) {
        free_blocks.push_back(block - 1);
    }

    block_reference_counts.resize(block_count, 0);
}

void BlockManager::retain_block(int block_id) {
    ++block_reference_counts[static_cast<std::size_t>(block_id)];
}

void BlockManager::release_block(int block_id) {
    int count = --block_reference_counts[static_cast<std::size_t>(block_id)];

    if (count == 0) free_blocks.push_back(block_id);
}

int BlockManager::add_request() {
    if (free_blocks.empty()) {
        return -1;
    }
    if (requests.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("Request IDs exhausted");
    }

    const auto request_id = static_cast<int>(requests.size());
    const auto new_block_id = free_blocks.back();

    const std::vector first_block{new_block_id};
    const Request request{first_block, 0};

    requests.push_back(request);
    free_blocks.pop_back();
    retain_block(new_block_id);

    return request_id;
}

int BlockManager::append_token(int req) {
    Request &request = requests[active_request_index(req)];
    const int offset = request.length % block_size;

    if (request.length > 0 && offset == 0) {
        if (free_blocks.empty()) return -1;

        const auto new_block_id = free_blocks.back();

        request.blocks.push_back(new_block_id);
        free_blocks.pop_back();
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
    return static_cast<int>(free_blocks.size());
}

std::size_t BlockManager::active_request_index(int req) const {
    const auto index = static_cast<std::size_t>(req);
    if (index >= requests.size() || requests[index].blocks.empty()) {
        throw std::out_of_range("Unknown or freed request ID");
    }
    return index;
}
