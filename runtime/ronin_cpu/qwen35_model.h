#pragma once

#include "gguf_reader.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace ronin::qwen35 {

// Owns the read-only GGUF mapping and an O(1) name -> zero-copy tensor view
// registry. TensorView::data remains valid for this object's lifetime.
class Qwen35Model {
public:
    Qwen35Model() = default;
    Qwen35Model(const Qwen35Model&) = delete;
    Qwen35Model& operator=(const Qwen35Model&) = delete;
    Qwen35Model(Qwen35Model&&) noexcept = default;
    Qwen35Model& operator=(Qwen35Model&&) noexcept = default;

    // Loads the pinned Qwen3.5 text-backbone contract. No tensor payload is
    // copied, transposed, or dequantized; the OS pages the file on demand.
    bool load_q4km(const std::string& path, std::string* error = nullptr);

    const gguf::TensorView* find_tensor(const std::string& name) const noexcept;
    const gguf::File& gguf_file() const noexcept { return file_; }
    std::uint64_t mapped_payload_bytes() const noexcept { return mapped_payload_bytes_; }
    std::size_t tensor_count() const noexcept { return tensors_.size(); }
    bool ready() const noexcept { return !tensors_.empty() && mapping_.data() != nullptr; }

private:
    // Declaration order matters: views and parsed descriptors are destroyed
    // before the mapping that backs their pointers.
    gguf::MappedFile mapping_;
    gguf::File file_;
    std::unordered_map<std::string, gguf::TensorView> tensors_;
    std::uint64_t mapped_payload_bytes_ = 0;
};

} // namespace ronin::qwen35
