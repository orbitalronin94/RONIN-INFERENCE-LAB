#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

// Convert [output_row][K_block] storage into [K_block][output_row] storage.
// The latter keeps the weights for a small output-row tile contiguous so a
// single Q8_K activation block can be reused across several output rows.
template <typename Block>
bool pack_q4k_row_major_to_block_major(const std::vector<Block>& source,
                                       int rows, int blocks,
                                       std::vector<Block>& destination) {
    if (rows <= 0 || blocks <= 0 || (rows % 4) != 0) return false;
    const std::size_t expected = static_cast<std::size_t>(rows) *
                                 static_cast<std::size_t>(blocks);
    if (source.size() != expected) return false;

    destination.resize(expected);
    for (int row = 0; row < rows; ++row) {
        for (int block = 0; block < blocks; ++block) {
            destination[static_cast<std::size_t>(block) * rows + row] =
                source[static_cast<std::size_t>(row) * blocks + block];
        }
    }
    return true;
}

// Pack directly from a mapped GGUF tensor payload. This avoids creating
// an intermediate vector in the source layout; the caller owns the mapping
// and must keep it alive until this function returns.
template <typename Block>
bool pack_q4k_bytes_to_block_major(const std::uint8_t* source,
                                   std::uint64_t source_bytes,
                                   int rows, int blocks,
                                   std::vector<Block>& destination) {
    if (source == nullptr || rows <= 0 || blocks <= 0 || (rows % 4) != 0)
        return false;
    const std::uint64_t count = static_cast<std::uint64_t>(rows) *
                                static_cast<std::uint64_t>(blocks);
    if (count > std::numeric_limits<std::uint64_t>::max() / sizeof(Block))
        return false;
    const std::uint64_t expected_bytes = count * sizeof(Block);
    if (source_bytes != expected_bytes ||
        count > static_cast<std::uint64_t>(destination.max_size()))
        return false;

    destination.resize(static_cast<std::size_t>(count));
    for (int row = 0; row < rows; ++row) {
        for (int block = 0; block < blocks; ++block) {
            const std::uint64_t source_index =
                static_cast<std::uint64_t>(row) * blocks + block;
            const std::size_t destination_index =
                static_cast<std::size_t>(block) * rows + row;
            std::memcpy(&destination[destination_index],
                        source + source_index * sizeof(Block), sizeof(Block));
        }
    }
    return true;
}

template <typename Block>
bool unpack_q4k_block_major_to_row_major(const std::vector<Block>& source,
                                         int rows, int blocks,
                                         std::vector<Block>& destination) {
    if (rows <= 0 || blocks <= 0 || (rows % 4) != 0) return false;
    const std::size_t expected = static_cast<std::size_t>(rows) *
                                 static_cast<std::size_t>(blocks);
    if (source.size() != expected) return false;

    destination.resize(expected);
    for (int block = 0; block < blocks; ++block) {
        for (int row = 0; row < rows; ++row) {
            destination[static_cast<std::size_t>(row) * blocks + block] =
                source[static_cast<std::size_t>(block) * rows + row];
        }
    }
    return true;
}
