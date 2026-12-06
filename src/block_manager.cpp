#include "block_manager.hpp"

#include <limits>
#include <stdexcept>

BlockManager::BlockManager(int num_blocks, int block_size) : block_size(block_size) {
    if (num_blocks < 0 || block_size <= 0 || num_blocks > std::numeric_limits<int>::max() / block_size) {
        throw std::invalid_argument("Block pool dimensions must fit in int token slots");
    }

    free_blocks.reserve(static_cast<std::size_t>(num_blocks));
    for (int block = num_blocks; block > 0; --block) {
        free_blocks.push_back(block - 1);
    }
}

int BlockManager::add_request() {
    if (free_blocks.empty()) {
        return -1;
    }
    if (requests.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("Request IDs exhausted");
    }

    const auto request_id = static_cast<int>(requests.size());
    const auto block_id = free_blocks.back();

    const std::vector first_block{block_id};
    const Request request{first_block, 0};

    requests.push_back(request);
    free_blocks.pop_back();

    return request_id;
}

int BlockManager::append_token(int req) {
    Request &request = requests[active_request_index(req)];
    const int offset = request.length % block_size;
    if (request.length > 0 && offset == 0) {
        if (free_blocks.empty()) {
            return -1;
        }

        request.blocks.push_back(free_blocks.back());
        free_blocks.pop_back();
    }

    const int slot = request.blocks.back() * block_size + offset;
    ++request.length;
    return slot;
}

void BlockManager::free_request(int req) {
    Request &request = requests[active_request_index(req)];
    free_blocks.insert(free_blocks.end(), request.blocks.rbegin(), request.blocks.rend());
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
