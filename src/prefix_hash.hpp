#pragma once

#include <array>
#include <cstddef>
#include <openssl/sha.h>

namespace prefix_cache {

using BlockHash = std::array<unsigned char, SHA256_DIGEST_LENGTH>;

BlockHash hash_block(const BlockHash &previous_hash, const int *tokens, std::size_t token_count);

}
