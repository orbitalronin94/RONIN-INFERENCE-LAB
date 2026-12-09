#pragma once

#include "gguf_reader.h"
#include "q4_k_layout.h"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ronin::gguf {

// GGML_TYPE_Q4_K in ggml.h. Keep this explicit until RoninCPU has a shared
// GGML type registry rather than silently accepting unrelated quant formats.
constexpr std::uint32_t kGgmlTypeQ4K = 12;

// Pack a 2-D [K, N] Q4_K TensorView directly into [K-block][output-row]
// order. The mapped file must outlive the call; the destination owns its bytes.
// This is a loader building block, not yet an automatic GGUF loader policy.
template <typename Block>
bool pack_q4k_tensor_view_block_major(const TensorView& tensor,
                                      std::vector<Block>& destination,
                                      std::string* error = nullptr,
                                      int tile_rows = 0) {
    auto fail = [&](const char* message) {
        if (error) *error = message;
        return false;
    };
    constexpr std::uint64_t kQ4KBlockElements = 256;
    constexpr std::uint64_t kQ4KBlockBytes = 144;
    static_assert(sizeof(Block) == kQ4KBlockBytes,
                  "Q4_K block-major packing requires 144-byte Q4_K blocks");
    if (tensor.data == nullptr) return fail("Q4_K tensor view has no data");
    if (tensor.ggml_type != kGgmlTypeQ4K)
        return fail("tensor type is not GGML_TYPE_Q4_K");
    if (tensor.dimensions.size() != 2)
        return fail("block-major Q4_K pack currently requires a 2-D tensor");

    const std::uint64_t k = tensor.dimensions[0];
    const std::uint64_t rows = tensor.dimensions[1];
    if (k == 0 || rows == 0 || (k % kQ4KBlockElements) != 0 || (rows % 4) != 0)
        return fail("Q4_K tensor dimensions are not block/four-row aligned");

    const std::uint64_t blocks = k / kQ4KBlockElements;
    if (rows > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
        blocks > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
        return fail("Q4_K tensor dimensions exceed packer limits");
    if (blocks != 0 && rows >
        std::numeric_limits<std::uint64_t>::max() / blocks)
        return fail("Q4_K tensor element count overflows");
    const std::uint64_t count = rows * blocks;
    if (count > std::numeric_limits<std::uint64_t>::max() / sizeof(Block))
        return fail("Q4_K tensor byte count overflows");
    const std::uint64_t expected_bytes = count * sizeof(Block);
    if (tensor.bytes != expected_bytes)
        return fail("Q4_K tensor byte count does not match dimensions");

    const bool packed = tile_rows == 0
        ? pack_q4k_bytes_to_block_major<Block>(
              tensor.data, tensor.bytes, static_cast<int>(rows),
              static_cast<int>(blocks), destination)
        : pack_q4k_bytes_to_block_major_tiled<Block>(
              tensor.data, tensor.bytes, static_cast<int>(rows),
              static_cast<int>(blocks), tile_rows, destination);
    if (!packed) return fail("Q4_K tensor payload packing failed");
    if (error) error->clear();
    return true;
}

}  // namespace ronin::gguf
