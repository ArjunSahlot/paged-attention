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

template <typename Handle, typename Operation>
int with_handle(Handle *handle, Operation operation) noexcept {
    if (handle == nullptr) {
        return -1;
    }
    try {
        return operation(*handle);
    } catch (...) {
        // Never propagate a C++ exception through ctypes.
        return -1;
    }
}

int copy_block_table(const BlockManager &manager, int request_id, int *blocks, int capacity) {
    if (blocks == nullptr || capacity < 0) {
        return -1;
    }
    const auto &block_table = manager.block_table(request_id);
    if (block_table.size() > static_cast<std::size_t>(capacity)) {
        return -1;
    }
    std::copy(block_table.begin(), block_table.end(), blocks);
    return static_cast<int>(block_table.size());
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
    return with_handle(static_cast<DecodeRequest *>(handle), [](DecodeRequest &request) {
        return request.manager.append_token(request.id);
    });
}

extern "C" int qwen_decode_sequence_length(const void *handle) noexcept {
    return with_handle(static_cast<const DecodeRequest *>(handle), [](const DecodeRequest &request) {
        return request.manager.seq_len(request.id);
    });
}

extern "C" int qwen_decode_copy_block_table(const void *handle, int *blocks, int capacity) noexcept {
    return with_handle(static_cast<const DecodeRequest *>(handle), [&](const DecodeRequest &request) {
        return copy_block_table(request.manager, request.id, blocks, capacity);
    });
}

extern "C" void *qwen_decode_create_manager(int num_blocks, int block_size) noexcept {
    try {
        return new BlockManager(num_blocks, block_size);
    } catch (...) {
        return nullptr;
    }
}

extern "C" void qwen_decode_destroy_manager(void *handle) noexcept {
    delete static_cast<BlockManager *>(handle);
}

extern "C" int qwen_decode_manager_add_request(void *handle) noexcept {
    return with_handle(static_cast<BlockManager *>(handle), [](BlockManager &manager) {
        return manager.add_request();
    });
}

extern "C" int qwen_decode_manager_append_token(void *handle, int request_id) noexcept {
    return with_handle(static_cast<BlockManager *>(handle), [request_id](BlockManager &manager) {
        return manager.append_token(request_id);
    });
}

extern "C" int qwen_decode_manager_sequence_length(const void *handle, int request_id) noexcept {
    return with_handle(static_cast<const BlockManager *>(handle), [request_id](const BlockManager &manager) {
        return manager.seq_len(request_id);
    });
}

extern "C" int qwen_decode_manager_copy_block_table(const void *handle, int request_id, int *blocks, int capacity) noexcept {
    return with_handle(static_cast<const BlockManager *>(handle), [&](const BlockManager &manager) {
        return copy_block_table(manager, request_id, blocks, capacity);
    });
}

extern "C" int qwen_decode_manager_free_request(void *handle, int request_id) noexcept {
    return with_handle(static_cast<BlockManager *>(handle), [request_id](BlockManager &manager) {
        manager.free_request(request_id);
        return 0;
    });
}

extern "C" int qwen_decode_manager_free_blocks(const void *handle) noexcept {
    return with_handle(static_cast<const BlockManager *>(handle), [](const BlockManager &manager) {
        return manager.num_free_blocks();
    });
}
