#include "gguf_reader.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <utility>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ronin::gguf {
namespace {

class BinaryReader {
public:
    explicit BinaryReader(const std::string& path) : stream_(path, std::ios::binary) {
        if (!stream_) {
            error_ = "cannot open GGUF file: " + path;
            return;
        }
        stream_.seekg(0, std::ios::end);
        const auto end = stream_.tellg();
        if (end < 0) {
            error_ = "cannot determine GGUF file size";
            return;
        }
        size_ = static_cast<std::uint64_t>(end);
        stream_.seekg(0, std::ios::beg);
        if (!stream_) error_ = "cannot seek to GGUF file start";
    }

    bool good() const { return error_.empty(); }
    const std::string& error() const { return error_; }
    std::uint64_t position() const { return position_; }
    std::uint64_t size() const { return size_; }
    std::uint64_t remaining() const { return position_ <= size_ ? size_ - position_ : 0; }

    bool bytes(void* destination, std::uint64_t count) {
        if (count > remaining()) return fail("truncated GGUF file");
        if (count > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
            return fail("read length exceeds stream limits");
        stream_.read(static_cast<char*>(destination), static_cast<std::streamsize>(count));
        if (!stream_ || static_cast<std::uint64_t>(stream_.gcount()) != count)
            return fail("failed to read GGUF bytes");
        position_ += count;
        return true;
    }

    bool u8(std::uint8_t& value) {
        std::uint8_t b = 0;
        if (!bytes(&b, 1)) return false;
        value = b;
        return true;
    }

    bool u16(std::uint16_t& value) {
        std::array<std::uint8_t, 2> b{};
        if (!bytes(b.data(), b.size())) return false;
        value = static_cast<std::uint16_t>(b[0]) |
                (static_cast<std::uint16_t>(b[1]) << 8);
        return true;
    }

    bool u32(std::uint32_t& value) {
        std::array<std::uint8_t, 4> b{};
        if (!bytes(b.data(), b.size())) return false;
        value = static_cast<std::uint32_t>(b[0]) |
                (static_cast<std::uint32_t>(b[1]) << 8) |
                (static_cast<std::uint32_t>(b[2]) << 16) |
                (static_cast<std::uint32_t>(b[3]) << 24);
        return true;
    }

    bool u64(std::uint64_t& value) {
        std::array<std::uint8_t, 8> b{};
        if (!bytes(b.data(), b.size())) return false;
        value = 0;
        for (unsigned i = 0; i < 8; ++i)
            value |= static_cast<std::uint64_t>(b[i]) << (8 * i);
        return true;
    }

    bool i8(std::int64_t& value) {
        std::uint8_t raw = 0;
        if (!u8(raw)) return false;
        value = static_cast<std::int8_t>(raw);
        return true;
    }

    bool i16(std::int64_t& value) {
        std::uint16_t raw = 0;
        if (!u16(raw)) return false;
        value = static_cast<std::int16_t>(raw);
        return true;
    }

    bool i32(std::int64_t& value) {
        std::uint32_t raw = 0;
        if (!u32(raw)) return false;
        value = static_cast<std::int32_t>(raw);
        return true;
    }

    bool i64(std::int64_t& value) {
        std::uint64_t raw = 0;
        if (!u64(raw)) return false;
        std::memcpy(&value, &raw, sizeof(value));
        return true;
    }

    bool f32(double& value) {
        std::uint32_t raw = 0;
        if (!u32(raw)) return false;
        float f = 0.0f;
        std::memcpy(&f, &raw, sizeof(f));
        value = static_cast<double>(f);
        return true;
    }

    bool f64(double& value) {
        std::uint64_t raw = 0;
        if (!u64(raw)) return false;
        std::memcpy(&value, &raw, sizeof(value));
        return true;
    }

    bool string(std::string& value, const ReadOptions& options) {
        std::uint64_t length = 0;
        if (!u64(length)) return false;
        if (length > options.max_string_bytes) return fail("GGUF string exceeds configured limit");
        if (length > remaining()) return fail("truncated GGUF string");
        value.resize(static_cast<std::size_t>(length));
        if (length && !bytes(value.data(), length)) return false;
        return true;
    }

    bool fail(const std::string& message) {
        if (error_.empty()) error_ = message + " at byte " + std::to_string(position_);
        return false;
    }

private:
    std::ifstream stream_;
    std::uint64_t size_ = 0;
    std::uint64_t position_ = 0;
    std::string error_;
};

bool checked_mul(std::uint64_t a, std::uint64_t b, std::uint64_t& result) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return false;
    result = a * b;
    return true;
}

bool align_up(std::uint64_t value, std::uint32_t alignment, std::uint64_t& result) {
    const std::uint64_t mask = static_cast<std::uint64_t>(alignment) - 1;
    if (value > std::numeric_limits<std::uint64_t>::max() - mask) return false;
    result = (value + mask) & ~mask;
    return true;
}

bool read_array(BinaryReader& reader, std::uint32_t element_type, std::uint64_t count,
                MetadataArray& output, const ReadOptions& options) {
    if (count > options.max_array_elements) return reader.fail("GGUF array exceeds configured element limit");
    std::uint64_t min_element_bytes = 0;
    switch (element_type) {
        case 0: case 1: case 7: min_element_bytes = 1; break;
        case 2: case 3: min_element_bytes = 2; break;
        case 4: case 5: case 6: min_element_bytes = 4; break;
        case 8: case 10: case 11: case 12: min_element_bytes = 8; break;
        default: return reader.fail("unsupported GGUF array element type " + std::to_string(element_type));
    }
    if (count > reader.remaining() / min_element_bytes)
        return reader.fail("truncated GGUF array payload");

    switch (element_type) {
        case 0: case 2: case 4: case 10: {
            std::vector<std::uint64_t> values;
            values.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
                std::uint64_t v = 0;
                if (element_type == 0) { std::uint8_t x=0; if (!reader.u8(x)) return false; v=x; }
                else if (element_type == 2) { std::uint16_t x=0; if (!reader.u16(x)) return false; v=x; }
                else if (element_type == 4) { std::uint32_t x=0; if (!reader.u32(x)) return false; v=x; }
                else if (!reader.u64(v)) return false;
                values.push_back(v);
            }
            output = std::move(values);
            return true;
        }
        case 1: case 3: case 5: case 11: {
            std::vector<std::int64_t> values;
            values.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
                std::int64_t v = 0;
                if (element_type == 1) { if (!reader.i8(v)) return false; }
                else if (element_type == 3) { if (!reader.i16(v)) return false; }
                else if (element_type == 5) { if (!reader.i32(v)) return false; }
                else if (!reader.i64(v)) return false;
                values.push_back(v);
            }
            output = std::move(values);
            return true;
        }
        case 6: case 12: {
            std::vector<double> values;
            values.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
                double v = 0.0;
                if (element_type == 6) { if (!reader.f32(v)) return false; }
                else if (!reader.f64(v)) return false;
                values.push_back(v);
            }
            output = std::move(values);
            return true;
        }
        case 7: {
            std::vector<bool> values;
            values.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
                std::uint8_t v = 0;
                if (!reader.u8(v)) return false;
                if (v > 1) return reader.fail("invalid GGUF boolean array element");
                values.push_back(v != 0);
            }
            output = std::move(values);
            return true;
        }
        case 8: {
            std::vector<std::string> values;
            values.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
                std::string v;
                if (!reader.string(v, options)) return false;
                values.push_back(std::move(v));
            }
            output = std::move(values);
            return true;
        }
        default:
            return reader.fail("unsupported GGUF array element type " + std::to_string(element_type));
    }
}

bool read_metadata_value(BinaryReader& reader, MetadataValue& output, const ReadOptions& options) {
    std::uint32_t type = 0;
    if (!reader.u32(type)) return false;
    switch (type) {
        case 0: { std::uint8_t v=0; if(!reader.u8(v)) return false; output=static_cast<std::uint64_t>(v); return true; }
        case 1: { std::int64_t v=0; if(!reader.i8(v)) return false; output=v; return true; }
        case 2: { std::uint16_t v=0; if(!reader.u16(v)) return false; output=static_cast<std::uint64_t>(v); return true; }
        case 3: { std::int64_t v=0; if(!reader.i16(v)) return false; output=v; return true; }
        case 4: { std::uint32_t v=0; if(!reader.u32(v)) return false; output=static_cast<std::uint64_t>(v); return true; }
        case 5: { std::int64_t v=0; if(!reader.i32(v)) return false; output=v; return true; }
        case 6: { double v=0; if(!reader.f32(v)) return false; output=v; return true; }
        case 7: {
            std::uint8_t v=0; if(!reader.u8(v)) return false;
            if(v>1) return reader.fail("invalid GGUF boolean metadata");
            output=(v!=0); return true;
        }
        case 8: { std::string v; if(!reader.string(v, options)) return false; output=std::move(v); return true; }
        case 9: {
            std::uint32_t element_type=0; std::uint64_t count=0;
            if(!reader.u32(element_type) || !reader.u64(count)) return false;
            MetadataArray array;
            if(!read_array(reader, element_type, count, array, options)) return false;
            output=std::move(array); return true;
        }
        case 10: { std::uint64_t v=0; if(!reader.u64(v)) return false; output=v; return true; }
        case 11: { std::int64_t v=0; if(!reader.i64(v)) return false; output=v; return true; }
        case 12: { double v=0; if(!reader.f64(v)) return false; output=v; return true; }
        default:
            return reader.fail("unsupported GGUF metadata type " + std::to_string(type));
    }
}

bool get_alignment(const File& file, std::uint32_t& alignment, std::string* error, std::uint32_t max_alignment) {
    const auto it = file.metadata.find("general.alignment");
    if (it == file.metadata.end()) {
        alignment = 32;
        return true;
    }
    std::uint64_t value = 0;
    if (const auto* u = std::get_if<std::uint64_t>(&it->second)) value = *u;
    else if (const auto* s = std::get_if<std::int64_t>(&it->second); s && *s > 0) value = static_cast<std::uint64_t>(*s);
    else {
        if (error) *error = "general.alignment must be a positive integer";
        return false;
    }
    if (value == 0 || value > max_alignment || (value & (value - 1)) != 0) {
        if (error) *error = "general.alignment must be a power of two within the configured limit";
        return false;
    }
    alignment = static_cast<std::uint32_t>(value);
    return true;
}

}  // namespace

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : fd_(other.fd_), data_(other.data_), size_(other.size_) {
    other.fd_ = -1;
    other.data_ = nullptr;
    other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        data_ = other.data_;
        size_ = other.size_;
        other.fd_ = -1;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

bool MappedFile::open_readonly(const std::string& path, std::string* error) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (error) *error = "cannot open mapped GGUF file: " + std::string(std::strerror(errno));
        return false;
    }
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
        if (error) *error = "cannot stat mapped GGUF file or file is empty";
        close();
        return false;
    }
    size_ = static_cast<std::uint64_t>(st.st_size);
    if (size_ > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        if (error) *error = "mapped GGUF file exceeds addressable size";
        close();
        return false;
    }
    void* mapped = ::mmap(nullptr, static_cast<std::size_t>(size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
        data_ = nullptr;
        if (error) *error = "mmap failed for GGUF file: " + std::string(std::strerror(errno));
        close();
        return false;
    }
    data_ = static_cast<const std::uint8_t*>(mapped);
    return true;
}

void MappedFile::close() noexcept {
    if (data_ && size_) ::munmap(const_cast<std::uint8_t*>(data_), static_cast<std::size_t>(size_));
    data_ = nullptr;
    size_ = 0;
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

const std::uint8_t* MappedFile::data() const noexcept { return data_; }
std::uint64_t MappedFile::size() const noexcept { return size_; }

std::optional<TensorView> map_tensor(
    const File& file, const MappedFile& mapping, const TensorInfo& tensor, std::string* error) {
    if (!mapping.data() || mapping.size() != file.file_size) {
        if (error) *error = "mapped file size does not match parsed GGUF file";
        return std::nullopt;
    }
    if (file.data_offset > file.file_size ||
        tensor.offset > std::numeric_limits<std::uint64_t>::max() - file.data_offset) {
        if (error) *error = "GGUF tensor absolute offset overflows";
        return std::nullopt;
    }
    if (file.alignment == 0 || tensor.offset % file.alignment != 0) {
        if (error) *error = "GGUF tensor offset is misaligned";
        return std::nullopt;
    }
    std::string size_error;
    const auto bytes = tensor_storage_bytes(tensor, &size_error);
    if (!bytes) {
        if (error) *error = size_error.empty()
            ? "cannot map tensor with unsupported GGML storage type " + std::to_string(tensor.ggml_type)
            : size_error;
        return std::nullopt;
    }
    const std::uint64_t absolute = file.data_offset + tensor.offset;
    if (absolute > file.file_size || *bytes > file.file_size - absolute) {
        if (error) *error = "mapped tensor payload is outside GGUF file bounds";
        return std::nullopt;
    }
    return TensorView{mapping.data() + absolute, *bytes, tensor.ggml_type, tensor.dimensions};
}

std::optional<std::uint64_t> tensor_storage_bytes(const TensorInfo& tensor, std::string* error) {
    struct TypeLayout { std::uint32_t block; std::uint32_t bytes; };
    TypeLayout layout{};
    switch (tensor.ggml_type) {
        case 0: layout = {1, 4}; break;      // F32
        case 1: layout = {1, 2}; break;      // F16
        case 2: layout = {32, 18}; break;    // Q4_0
        case 3: layout = {32, 20}; break;    // Q4_1
        case 6: layout = {32, 22}; break;    // Q5_0
        case 7: layout = {32, 24}; break;    // Q5_1
        case 8: layout = {32, 34}; break;    // Q8_0
        case 10: layout = {256, 84}; break;  // Q2_K
        case 11: layout = {256, 110}; break; // Q3_K
        case 12: layout = {256, 144}; break; // Q4_K
        case 13: layout = {256, 176}; break; // Q5_K
        case 14: layout = {256, 210}; break; // Q6_K
        case 15: layout = {256, 292}; break; // Q8_K
        default:
            if (error) *error = "unsupported GGML tensor type " +
                std::to_string(tensor.ggml_type) + " for tensor " + tensor.name;
            return std::nullopt;
    }
    if (tensor.dimensions.empty()) {
        if (error) *error = "tensor has no dimensions: " + tensor.name;
        return std::nullopt;
    }
    if (tensor.dimensions[0] == 0 || tensor.dimensions[0] % layout.block != 0) {
        if (error) *error = "tensor dimension 0 is incompatible with GGML block size: " + tensor.name;
        return std::nullopt;
    }
    std::uint64_t blocks = tensor.dimensions[0] / layout.block;
    for (std::size_t i = 1; i < tensor.dimensions.size(); ++i) {
        if (!checked_mul(blocks, tensor.dimensions[i], blocks)) {
            if (error) *error = "tensor element count overflows: " + tensor.name;
            return std::nullopt;
        }
    }
    std::uint64_t bytes = 0;
    if (!checked_mul(blocks, layout.bytes, bytes)) {
        if (error) *error = "tensor byte size overflows: " + tensor.name;
        return std::nullopt;
    }
    return bytes;
}

std::optional<File> read_file(const std::string& path, std::string* error, const ReadOptions& options) {
    BinaryReader reader(path);
    if (!reader.good()) {
        if (error) *error = reader.error();
        return std::nullopt;
    }
    if (reader.size() < 24) {
        if (error) *error = "GGUF file is smaller than its fixed header";
        return std::nullopt;
    }

    std::array<char, 4> magic{};
    if (!reader.bytes(magic.data(), magic.size())) {
        if (error) *error = reader.error();
        return std::nullopt;
    }
    if (magic != std::array<char, 4>{{'G','G','U','F'}}) {
        if (error) *error = "invalid GGUF magic";
        return std::nullopt;
    }

    File file;
    if (!reader.u32(file.version) || !reader.u64(file.tensor_count) || !reader.u64(file.metadata_count)) {
        if (error) *error = reader.error();
        return std::nullopt;
    }
    if (file.version != 2 && file.version != 3) {
        if (error) *error = "unsupported GGUF version " + std::to_string(file.version);
        return std::nullopt;
    }
    if (file.tensor_count > options.max_tensors || file.metadata_count > options.max_metadata_entries) {
        if (error) *error = "GGUF header counts exceed configured limits";
        return std::nullopt;
    }
    file.file_size = reader.size();
    file.metadata.reserve(static_cast<std::size_t>(file.metadata_count));

    for (std::uint64_t i = 0; i < file.metadata_count; ++i) {
        std::string key;
        MetadataValue value;
        if (!reader.string(key, options) || !read_metadata_value(reader, value, options)) {
            if (error) *error = reader.error();
            return std::nullopt;
        }
        if (!file.metadata.emplace(std::move(key), std::move(value)).second) {
            if (error) *error = "duplicate GGUF metadata key";
            return std::nullopt;
        }
    }

    file.tensors.reserve(static_cast<std::size_t>(file.tensor_count));
    std::set<std::string> tensor_names;
    for (std::uint64_t i = 0; i < file.tensor_count; ++i) {
        TensorInfo tensor;
        std::uint32_t dimensions = 0;
        if (!reader.string(tensor.name, options) || !reader.u32(dimensions)) {
            if (error) *error = reader.error();
            return std::nullopt;
        }
        if (dimensions == 0 || dimensions > options.max_dimensions) {
            if (error) *error = "invalid tensor dimension count for " + tensor.name;
            return std::nullopt;
        }
        tensor.dimensions.resize(dimensions);
        for (auto& dimension : tensor.dimensions) {
            if (!reader.u64(dimension)) {
                if (error) *error = reader.error();
                return std::nullopt;
            }
            if (dimension == 0) {
                if (error) *error = "zero-sized tensor dimension: " + tensor.name;
                return std::nullopt;
            }
        }
        if (!reader.u32(tensor.ggml_type) || !reader.u64(tensor.offset)) {
            if (error) *error = reader.error();
            return std::nullopt;
        }
        if (!tensor_names.insert(tensor.name).second) {
            if (error) *error = "duplicate GGUF tensor name: " + tensor.name;
            return std::nullopt;
        }
        file.tensors.push_back(std::move(tensor));
    }

    if (!get_alignment(file, file.alignment, error, options.max_alignment)) return std::nullopt;
    if (!align_up(reader.position(), file.alignment, file.data_offset) || file.data_offset > file.file_size) {
        if (error) *error = "invalid or overflowing GGUF tensor data offset";
        return std::nullopt;
    }
    const std::uint64_t data_size = file.file_size - file.data_offset;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> tensor_ranges;
    tensor_ranges.reserve(file.tensors.size());
    for (const auto& tensor : file.tensors) {
        if (tensor.offset % file.alignment != 0) {
            if (error) *error = "tensor offset is not aligned: " + tensor.name;
            return std::nullopt;
        }
        if (tensor.offset >= data_size) {
            if (error) *error = "tensor offset is outside GGUF data section: " + tensor.name;
            return std::nullopt;
        }
        std::string size_error;
        const auto bytes = tensor_storage_bytes(tensor, &size_error);
        if (bytes) {
            std::uint64_t end = 0;
            if (tensor.offset > std::numeric_limits<std::uint64_t>::max() - *bytes) {
                if (error) *error = "tensor offset plus size overflows: " + tensor.name;
                return std::nullopt;
            }
            end = tensor.offset + *bytes;
            if (end > data_size) {
                if (error) *error = "tensor payload is truncated: " + tensor.name;
                return std::nullopt;
            }
            tensor_ranges.emplace_back(tensor.offset, end);
        } else if (!size_error.empty()) {
            if (error) *error = size_error;
            return std::nullopt;
        }
    }
    std::sort(tensor_ranges.begin(), tensor_ranges.end());
    for (std::size_t i = 1; i < tensor_ranges.size(); ++i) {
        if (tensor_ranges[i].first < tensor_ranges[i - 1].second) {
            if (error) *error = "overlapping GGUF tensor payloads";
            return std::nullopt;
        }
    }

    return file;
}

}  // namespace ronin::gguf
