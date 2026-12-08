#include "block_manager.hpp"

#include <algorithm>
#include <memory>

namespace {

struct DecodeRequest {
    BlockManager manager;
    const int id;

    DecodeRequest(int num_blocks, int block_size)
        : manager(num_blocks, block_size), id(manager.add_request()) {}
};

template <typename Request, typename Operation>
int with_request(Request *request, Operation operation) noexcept {
    if (request == nullptr) {
        return -1;
    }
    try {
        return operation(*request);
    } catch (...) {
        // Never propagate a C++ exception through ctypes.
        return -1;
    }
}

} // namespace

extern "C" void *qwen_decode_create_request(int num_blocks, int block_size) noexcept {
    try {
        auto request = std::make_unique<DecodeRequest>(num_blocks, block_size);
        return request->id < 0 ? nullptr : request.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void qwen_decode_destroy_request(void *handle) noexcept {
    delete static_cast<DecodeRequest *>(handle);
}

extern "C" int qwen_decode_append_token(void *handle) noexcept {
    return with_request(static_cast<DecodeRequest *>(handle), [](DecodeRequest &request) {
        return request.manager.append_token(request.id);
    });
}

extern "C" int qwen_decode_sequence_length(const void *handle) noexcept {
    return with_request(static_cast<const DecodeRequest *>(handle), [](const DecodeRequest &request) {
        return request.manager.seq_len(request.id);
    });
}

extern "C" int qwen_decode_copy_block_table(const void *handle, int *blocks, int capacity) noexcept {
    if (blocks == nullptr || capacity < 0) {
        return -1;
    }
    return with_request(static_cast<const DecodeRequest *>(handle), [&](const DecodeRequest &request) {
        const auto &block_table = request.manager.block_table(request.id);
        if (block_table.size() > static_cast<std::size_t>(capacity)) {
            return -1;
        }
        std::copy(block_table.begin(), block_table.end(), blocks);
        return static_cast<int>(block_table.size());
    });
}
