#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace ronin::gguf {

using MetadataArray = std::variant<
    std::vector<std::uint64_t>,
    std::vector<std::int64_t>,
    std::vector<double>,
    std::vector<bool>,
    std::vector<std::string>>;

using MetadataValue = std::variant<
    std::uint64_t,
    std::int64_t,
    double,
    bool,
    std::string,
    MetadataArray>;

struct TensorInfo {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    std::uint32_t ggml_type = 0;
    std::uint64_t offset = 0;
};

struct File {
    std::uint32_t version = 0;
    std::uint64_t tensor_count = 0;
    std::uint64_t metadata_count = 0;
    std::uint32_t alignment = 32;
    std::uint64_t data_offset = 0;
    std::uint64_t file_size = 0;
    std::unordered_map<std::string, MetadataValue> metadata;
    std::vector<TensorInfo> tensors;
};

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    bool open_readonly(const std::string& path, std::string* error = nullptr);
    void close() noexcept;
    const std::uint8_t* data() const noexcept;
    std::uint64_t size() const noexcept;

private:
    int fd_ = -1;
    const std::uint8_t* data_ = nullptr;
    std::uint64_t size_ = 0;
};

struct TensorView {
    const std::uint8_t* data = nullptr;
    std::uint64_t bytes = 0;
    std::uint32_t ggml_type = 0;
    const std::vector<std::uint64_t>* dimensions = nullptr;
};

// Produces a zero-copy view into a read-only mapped GGUF payload.
std::optional<TensorView> map_tensor(
    const File& file,
    const MappedFile& mapping,
    const TensorInfo& tensor,
    std::string* error = nullptr);

struct ReadOptions {
    std::uint64_t max_tensors = 100'000;
    std::uint64_t max_metadata_entries = 100'000;
    std::uint64_t max_string_bytes = 1ULL << 20;
    std::uint64_t max_array_elements = 1'000'000;
    std::uint32_t max_dimensions = 4;
    std::uint32_t max_alignment = 1U << 20;
};

// Reads GGUF v2/v3 headers, metadata and tensor descriptors. Tensor payloads
// remain on disk; this parser does not mmap or allocate model weights.
std::optional<File> read_file(
    const std::string& path,
    std::string* error = nullptr,
    const ReadOptions& options = {});

// Returns the encoded byte size for the common GGML tensor types implemented
// here. Unknown types return nullopt rather than guessing their block layout.
std::optional<std::uint64_t> tensor_storage_bytes(
    const TensorInfo& tensor,
    std::string* error = nullptr);

}  // namespace ronin::gguf
