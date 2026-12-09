#include "../runtime/ronin_cpu/gguf_reader.h"
#include "../runtime/ronin_cpu/q4_k_gguf_layout.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace ronin::gguf;

struct Q4KTestBlock {
    std::uint8_t bytes[144];
};
static_assert(sizeof(Q4KTestBlock) == 144, "Q4_K test block size");

static void put_u8(std::vector<std::uint8_t>& b, std::uint8_t v) { b.push_back(v); }
static void put_u32(std::vector<std::uint8_t>& b, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
static void put_u64(std::vector<std::uint8_t>& b, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
static void put_string(std::vector<std::uint8_t>& b, const std::string& s) {
    put_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
static void put_meta_string(std::vector<std::uint8_t>& b, const std::string& key, const std::string& value) {
    put_string(b, key); put_u32(b, 8); put_string(b, value);
}
static void write_file(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    assert(static_cast<bool>(out));
}

static std::vector<std::uint8_t> valid_fixture() {
    std::vector<std::uint8_t> b{'G','G','U','F'};
    put_u32(b, 3);       // GGUF v3
    put_u64(b, 1);       // tensor count
    put_u64(b, 3);       // metadata count

    put_string(b, "general.alignment"); put_u32(b, 4); put_u32(b, 32);
    put_meta_string(b, "general.architecture", "llama");

    put_string(b, "tokenizer.ggml.tokens");
    put_u32(b, 9);       // ARRAY
    put_u32(b, 8);       // STRING elements
    put_u64(b, 2);
    put_string(b, "alpha");
    put_string(b, "beta");

    put_string(b, "token_embd.weight");
    put_u32(b, 2);       // 2 dimensions
    put_u64(b, 256);
    put_u64(b, 1);
    put_u32(b, 12);      // GGML_TYPE_Q4_K
    put_u64(b, 0);       // relative data offset

    while (b.size() % 32) b.push_back(0);
    b.resize(b.size() + 144, 0); // one Q4_K block
    return b;
}

static std::vector<std::uint8_t> q4k_matrix_fixture() {
    std::vector<std::uint8_t> b{'G','G','U','F'};
    put_u32(b, 3);
    put_u64(b, 1); // tensor count
    put_u64(b, 0); // metadata count
    put_string(b, "projection.weight");
    put_u32(b, 2); // 2-D [K, N]
    put_u64(b, 512); // two Q4_K blocks per output row
    put_u64(b, 4);   // four output rows
    put_u32(b, 12);  // GGML_TYPE_Q4_K
    put_u64(b, 0);
    while (b.size() % 32) b.push_back(0);
    for (int row = 0; row < 4; ++row) {
        for (int block = 0; block < 2; ++block) {
            const std::uint8_t marker = static_cast<std::uint8_t>(row * 2 + block);
            b.insert(b.end(), 144, marker);
        }
    }
    return b;
}

static std::vector<std::uint8_t> unsupported_type_fixture() {
    std::vector<std::uint8_t> b{'G','G','U','F'};
    put_u32(b, 3); put_u64(b, 1); put_u64(b, 0);
    put_string(b, "unknown.weight");
    put_u32(b, 1); put_u64(b, 256);
    put_u32(b, 999); // deliberately unsupported GGML type
    put_u64(b, 0);
    while (b.size() % 32) b.push_back(0);
    b.resize(b.size() + 144, 0);
    return b;
}

static std::vector<std::uint8_t> overflowing_shape_fixture() {
    std::vector<std::uint8_t> b{'G','G','U','F'};
    put_u32(b, 3); put_u64(b, 1); put_u64(b, 0);
    put_string(b, "overflow.weight");
    put_u32(b, 2); put_u64(b, 256);
    put_u64(b, std::numeric_limits<std::uint64_t>::max());
    put_u32(b, 12); put_u64(b, 0);
    while (b.size() % 32) b.push_back(0);
    // Keep the first block in-bounds so the checked size multiplication is
    // the failure under test, rather than the earlier offset-bounds guard.
    b.resize(b.size() + 144, 0);
    return b;
}

static std::vector<std::uint8_t> overlapping_tensor_fixture() {
    std::vector<std::uint8_t> b{'G','G','U','F'};
    put_u32(b, 3);
    put_u64(b, 2); // two tensor descriptors
    put_u64(b, 0);
    for (const char* name : {"first.weight", "second.weight"}) {
        put_string(b, name);
        put_u32(b, 1);
        put_u64(b, 256);
        put_u32(b, 12); // Q4_K
        put_u64(b, 0);  // intentionally overlapping payload range
    }
    while (b.size() % 32) b.push_back(0);
    b.resize(b.size() + 144, 0);
    return b;
}

static std::filesystem::path temp_path(const char* suffix) {
    return std::filesystem::temp_directory_path() /
           (std::string("ronin-gguf-reader-") + suffix + ".gguf");
}

int main() {
    const auto valid_path = temp_path("valid");
    const auto valid = valid_fixture();
    write_file(valid_path, valid);

    std::string error;
    const auto parsed = read_file(valid_path.string(), &error);
    assert(parsed.has_value() && error.empty());
    assert(parsed->version == 3);
    assert(parsed->tensor_count == 1);
    assert(parsed->metadata_count == 3);
    assert(parsed->alignment == 32);
    assert(parsed->data_offset % 32 == 0);
    assert(parsed->tensors.size() == 1);
    assert(parsed->tensors[0].name == "token_embd.weight");
    assert(parsed->tensors[0].ggml_type == 12);
    assert(parsed->tensors[0].dimensions.size() == 2);
    assert(parsed->tensors[0].dimensions[0] == 256);
    assert(tensor_storage_bytes(parsed->tensors[0]).value() == 144);

    const auto* architecture = std::get_if<std::string>(
        &parsed->metadata.at("general.architecture"));
    assert(architecture && *architecture == "llama");

    const auto* token_array = std::get_if<MetadataArray>(
        &parsed->metadata.at("tokenizer.ggml.tokens"));
    assert(token_array);
    const auto* tokens = std::get_if<std::vector<std::string>>(token_array);
    assert(tokens && tokens->size() == 2 && (*tokens)[1] == "beta");

    MappedFile mapping;
    error.clear();
    assert(mapping.open_readonly(valid_path.string(), &error));
    const auto tensor_view = map_tensor(*parsed, mapping, parsed->tensors[0], &error);
    assert(tensor_view.has_value() && error.empty());
    assert(tensor_view->bytes == 144);
    assert(tensor_view->ggml_type == 12);
    assert(tensor_view->data == mapping.data() + parsed->data_offset);
    assert(tensor_view->dimensions.at(0) == 256);
    MappedFile moved_mapping = std::move(mapping);
    assert(mapping.data() == nullptr && moved_mapping.data() != nullptr);

    // Exercise the real mmap -> GGUF TensorView -> Q4_K block-major pack path.
    const auto q4k_path = temp_path("q4k-matrix");
    write_file(q4k_path, q4k_matrix_fixture());
    const auto q4k_file = read_file(q4k_path.string(), &error);
    assert(q4k_file.has_value() && q4k_file->tensors.size() == 1);
    MappedFile q4k_mapping;
    assert(q4k_mapping.open_readonly(q4k_path.string(), &error));
    const auto q4k_view = map_tensor(
        *q4k_file, q4k_mapping, q4k_file->tensors[0], &error);
    assert(q4k_view.has_value() && q4k_view->bytes == 8 * 144);
    std::vector<Q4KTestBlock> packed_blocks;
    assert(pack_q4k_tensor_view_block_major(
        *q4k_view, packed_blocks, &error));
    assert(packed_blocks.size() == 8);
    std::vector<Q4KTestBlock> tiled_packed;
    assert(pack_q4k_tensor_view_block_major(
        *q4k_view, tiled_packed, &error, 2));
    assert(tiled_packed.size() == packed_blocks.size());
    assert(std::memcmp(tiled_packed.data(), packed_blocks.data(),
                       packed_blocks.size() * sizeof(Q4KTestBlock)) == 0);
    // Source is [row][K-block], destination is [K-block][row].
    for (int block = 0; block < 2; ++block) {
        for (int row = 0; row < 4; ++row) {
            const std::uint8_t expected = static_cast<std::uint8_t>(row * 2 + block);
            assert(packed_blocks[block * 4 + row].bytes[0] == expected);
        }
    }

    // Bad magic must fail deterministically.
    auto bad_magic = valid;
    bad_magic[0] = 'X';
    const auto bad_magic_path = temp_path("bad-magic");
    write_file(bad_magic_path, bad_magic);
    error.clear();
    assert(!read_file(bad_magic_path.string(), &error).has_value());
    assert(error.find("magic") != std::string::npos);

    // A tensor payload shorter than its declared Q4_K storage must fail.
    auto truncated = valid;
    truncated.resize(truncated.size() - 8);
    const auto truncated_path = temp_path("truncated");
    write_file(truncated_path, truncated);
    error.clear();
    assert(!read_file(truncated_path.string(), &error).has_value());
    assert(error.find("truncated") != std::string::npos);

    // Unsupported versions must not be interpreted as a compatible layout.
    auto bad_version = valid;
    bad_version[4] = 4;
    const auto bad_version_path = temp_path("bad-version");
    write_file(bad_version_path, bad_version);
    error.clear();
    assert(!read_file(bad_version_path.string(), &error).has_value());
    assert(error.find("version") != std::string::npos);

    // Misaligned tensor offsets must be rejected.
    auto bad_offset = valid;
    // The tensor offset is the final u64 before the data alignment padding.
    // Locate the known zero offset at the end of the tensor descriptor.
    const std::size_t offset_pos = valid.size() - 144 - (valid.size() % 32 == 0 ? 0 : valid.size() % 32);
    (void) offset_pos;
    // Rebuild a fixture with offset=1 to keep the mutation unambiguous.
    std::vector<std::uint8_t> misaligned{'G','G','U','F'};
    put_u32(misaligned, 3); put_u64(misaligned, 1); put_u64(misaligned, 0);
    put_string(misaligned, "tensor"); put_u32(misaligned, 1); put_u64(misaligned, 256);
    put_u32(misaligned, 12); put_u64(misaligned, 1);
    while (misaligned.size() % 32) misaligned.push_back(0);
    misaligned.resize(misaligned.size() + 144, 0);
    const auto misaligned_path = temp_path("misaligned");
    write_file(misaligned_path, misaligned);
    error.clear();
    assert(!read_file(misaligned_path.string(), &error).has_value());
    assert(error.find("aligned") != std::string::npos);

    // Unknown tensor storage types are rejected, never size-guessed.
    const auto unsupported_path = temp_path("unsupported-type");
    write_file(unsupported_path, unsupported_type_fixture());
    error.clear();
    assert(!read_file(unsupported_path.string(), &error).has_value());
    assert(error.find("unsupported GGML tensor type") != std::string::npos);

    // Tensor byte-size multiplication must reject hostile overflowing dimensions.
    const auto overflow_path = temp_path("overflowing-shape");
    write_file(overflow_path, overflowing_shape_fixture());
    error.clear();
    assert(!read_file(overflow_path.string(), &error).has_value());
    assert(error.find("overflows") != std::string::npos);

    // Two individually in-bounds tensor descriptors must not alias payload bytes.
    const auto overlap_path = temp_path("overlapping-tensors");
    write_file(overlap_path, overlapping_tensor_fixture());
    error.clear();
    assert(!read_file(overlap_path.string(), &error).has_value());
    assert(error.find("overlapping") != std::string::npos);

    // Alignment metadata must be a positive power of two.
    std::vector<std::uint8_t> bad_alignment{'G','G','U','F'};
    put_u32(bad_alignment, 3); put_u64(bad_alignment, 0); put_u64(bad_alignment, 1);
    put_string(bad_alignment, "general.alignment"); put_u32(bad_alignment, 4); put_u32(bad_alignment, 3);
    const auto bad_alignment_path = temp_path("bad-alignment");
    write_file(bad_alignment_path, bad_alignment);
    error.clear();
    assert(!read_file(bad_alignment_path.string(), &error).has_value());
    assert(error.find("power of two") != std::string::npos);

    // Quantized dimensions must respect the GGML block size.
    std::vector<std::uint8_t> bad_block{'G','G','U','F'};
    put_u32(bad_block, 3); put_u64(bad_block, 1); put_u64(bad_block, 0);
    put_string(bad_block, "bad_q4k"); put_u32(bad_block, 1); put_u64(bad_block, 255);
    put_u32(bad_block, 12); put_u64(bad_block, 0);
    while (bad_block.size() % 32) bad_block.push_back(0);
    bad_block.resize(bad_block.size() + 144, 0);
    const auto bad_block_path = temp_path("bad-block");
    write_file(bad_block_path, bad_block);
    error.clear();
    assert(!read_file(bad_block_path.string(), &error).has_value());
    assert(error.find("block size") != std::string::npos);

    std::filesystem::remove(unsupported_path);
    std::filesystem::remove(overflow_path);
    std::filesystem::remove(overlap_path);
    std::filesystem::remove(q4k_path);
    std::filesystem::remove(valid_path);
    std::filesystem::remove(bad_magic_path);
    std::filesystem::remove(truncated_path);
    std::filesystem::remove(bad_version_path);
    std::filesystem::remove(misaligned_path);
    std::filesystem::remove(bad_alignment_path);
    std::filesystem::remove(bad_block_path);

    std::cout << "GGUF v2/v3 metadata and tensor descriptor tests: PASS\n";
    return 0;
}
