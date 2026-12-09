#include "qwen35_model.h"

#include <cmath>
#include <limits>
#include <utility>

namespace ronin::qwen35 {
namespace {

bool metadata_u64(const gguf::File& file, const char* key, std::uint64_t expected) {
    const auto it = file.metadata.find(key);
    if (it == file.metadata.end()) return false;
    if (const auto* value = std::get_if<std::uint64_t>(&it->second))
        return *value == expected;
    if (const auto* value = std::get_if<std::int64_t>(&it->second))
        return *value >= 0 && static_cast<std::uint64_t>(*value) == expected;
    return false;
}

bool metadata_f64(const gguf::File& file, const char* key, double expected) {
    const auto it = file.metadata.find(key);
    if (it == file.metadata.end()) return false;
    if (const auto* value = std::get_if<double>(&it->second))
        return std::fabs(*value - expected) <= 1e-12;
    if (const auto* value = std::get_if<std::uint64_t>(&it->second))
        return static_cast<double>(*value) == expected;
    return false;
}

bool has_tensor(const gguf::File& file, const std::string& name) {
    for (const auto& tensor : file.tensors)
        if (tensor.name == name) return true;
    return false;
}

bool validate_contract(const gguf::File& file, std::string* error) {
    const auto architecture = file.metadata.find("general.architecture");
    const auto* architecture_name = architecture == file.metadata.end()
        ? nullptr : std::get_if<std::string>(&architecture->second);
    if (!architecture_name || *architecture_name != "qwen35") {
        if (error) *error = "expected general.architecture=qwen35";
        return false;
    }

    struct Requirement { const char* key; std::uint64_t value; };
    static constexpr Requirement required[] = {
        {"qwen35.block_count", 32},
        {"qwen35.embedding_length", 2560},
        {"qwen35.feed_forward_length", 9216},
        {"qwen35.attention.head_count", 16},
        {"qwen35.attention.head_count_kv", 4},
        {"qwen35.attention.key_length", 256},
        {"qwen35.attention.value_length", 256},
        {"qwen35.full_attention_interval", 4},
        {"qwen35.ssm.conv_kernel", 4},
        {"qwen35.ssm.state_size", 128},
        {"qwen35.ssm.group_count", 16},
        {"qwen35.ssm.time_step_rank", 32},
        {"qwen35.ssm.inner_size", 4096},
        {"qwen35.rope.dimension_count", 64},
    };
    for (const auto& item : required) {
        if (!metadata_u64(file, item.key, item.value)) {
            if (error) *error = std::string("Qwen3.5 metadata contract mismatch: ") + item.key;
            return false;
        }
    }
    if (!metadata_f64(file, "qwen35.attention.layer_norm_rms_epsilon", 1e-6)) {
        if (error) *error = "Qwen3.5 RMSNorm epsilon mismatch";
        return false;
    }
    if (file.tensor_count != 426 || file.tensors.size() != 426) {
        if (error) *error = "expected exactly 426 Qwen3.5-4B GGUF tensors";
        return false;
    }
    if (!has_tensor(file, "token_embd.weight") ||
        !has_tensor(file, "output_norm.weight")) {
        if (error) *error = "missing token embedding or output norm tensor";
        return false;
    }
    for (std::uint64_t layer = 0; layer < 32; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        if (!has_tensor(file, prefix + "attn_norm.weight") ||
            !has_tensor(file, prefix + "ffn_gate.weight") ||
            !has_tensor(file, prefix + "ffn_up.weight") ||
            !has_tensor(file, prefix + "ffn_down.weight")) {
            if (error) *error = "incomplete core tensor set at layer " + std::to_string(layer);
            return false;
        }
        const bool full_attention = (layer + 1) % 4 == 0;
        if (!has_tensor(file, prefix + (full_attention ? "attn_q.weight" : "attn_qkv.weight"))) {
            if (error) *error = "missing attention projection at layer " + std::to_string(layer);
            return false;
        }
    }
    return true;
}

} // namespace

bool Qwen35Model::load_q4km(const std::string& path, std::string* error) {
    tensors_.clear();
    mapped_payload_bytes_ = 0;
    mapping_.close();
    file_ = gguf::File{};

    std::string local_error;
    auto parsed = gguf::read_file(path, &local_error);
    if (!parsed) {
        if (error) *error = "GGUF parse failed: " + local_error;
        return false;
    }
    if (!validate_contract(*parsed, &local_error)) {
        if (error) *error = local_error;
        return false;
    }

    gguf::MappedFile next_mapping;
    if (!next_mapping.open_readonly(path, &local_error)) {
        if (error) *error = "GGUF mmap failed: " + local_error;
        return false;
    }
    if (next_mapping.size() != parsed->file_size) {
        if (error) *error = "GGUF changed between parse and mmap";
        return false;
    }

    std::unordered_map<std::string, gguf::TensorView> next_tensors;
    next_tensors.reserve(parsed->tensors.size());
    std::uint64_t next_payload_bytes = 0;
    for (const auto& descriptor : parsed->tensors) {
        auto view = gguf::map_tensor(*parsed, next_mapping, descriptor, &local_error);
        if (!view) {
            if (error) *error = "cannot map " + descriptor.name + ": " + local_error;
            return false;
        }
        if (view->bytes > std::numeric_limits<std::uint64_t>::max() - next_payload_bytes) {
            if (error) *error = "mapped GGUF payload byte count overflow";
            return false;
        }
        next_payload_bytes += view->bytes;
        next_tensors.emplace(descriptor.name, std::move(*view));
    }
    if (next_tensors.size() != parsed->tensor_count) {
        if (error) *error = "tensor registry count differs from GGUF descriptor count";
        return false;
    }

    // Moving MappedFile transfers the mmap address without relocating it, so
    // the TensorView pointers assembled above remain valid.
    file_ = std::move(*parsed);
    mapping_ = std::move(next_mapping);
    tensors_ = std::move(next_tensors);
    mapped_payload_bytes_ = next_payload_bytes;
    return true;
}

const gguf::TensorView* Qwen35Model::find_tensor(const std::string& name) const noexcept {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

} // namespace ronin::qwen35
