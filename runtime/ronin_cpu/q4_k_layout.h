#pragma once

#include <cstddef>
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
