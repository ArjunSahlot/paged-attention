#include "prefix_hash.hpp"

#include <cstring>
#include <openssl/sha.h>
#include <stdexcept>
#include <vector>

namespace prefix_cache {

BlockHash hash_block(const BlockHash &previous_hash, const int *tokens, std::size_t token_count) {
    constexpr auto digest_byte_count = BlockHash{}.size();
    const auto token_byte_count = token_count * sizeof(*tokens);
    std::vector<unsigned char> input(digest_byte_count + token_byte_count);
    std::memcpy(input.data(), previous_hash.data(), digest_byte_count);
    if (token_count != 0) {
        std::memcpy(input.data() + digest_byte_count, tokens, token_byte_count);
    }

    BlockHash digest{};
    if (SHA256(input.data(), input.size(), digest.data()) == nullptr) {
        throw std::runtime_error("Could not hash a prefix block");
    }
    return digest;
}

}
