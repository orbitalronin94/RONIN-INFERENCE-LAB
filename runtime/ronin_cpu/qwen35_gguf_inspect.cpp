// Qwen3.5-4B GGUF architecture contract inspector.
// This is the first model-specific loader gate; it does not execute inference.
#include "gguf_reader.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_set>
#include <variant>

namespace {

bool get_u64(const ronin::gguf::File& file, const std::string& key,
             std::uint64_t& value) {
    const auto it = file.metadata.find(key);
    if (it == file.metadata.end()) return false;
    if (const auto* v = std::get_if<std::uint64_t>(&it->second)) {
        value = *v;
        return true;
    }
    if (const auto* v = std::get_if<std::int64_t>(&it->second); v && *v >= 0) {
        value = static_cast<std::uint64_t>(*v);
        return true;
    }
    return false;
}

bool get_f64(const ronin::gguf::File& file, const std::string& key,
             double& value) {
    const auto it = file.metadata.find(key);
    if (it == file.metadata.end()) return false;
    if (const auto* v = std::get_if<double>(&it->second)) {
        value = *v;
        return true;
    }
    if (const auto* v = std::get_if<std::uint64_t>(&it->second)) {
        value = static_cast<double>(*v);
        return true;
    }
    return false;
}

bool get_string(const ronin::gguf::File& file, const std::string& key,
                std::string& value) {
    const auto it = file.metadata.find(key);
    if (it == file.metadata.end()) return false;
    const auto* v = std::get_if<std::string>(&it->second);
    if (!v) return false;
    value = *v;
    return true;
}

bool require_u64(const ronin::gguf::File& file, const std::string& key,
                 std::uint64_t expected) {
    std::uint64_t actual = 0;
    if (!get_u64(file, key, actual)) {
        std::cerr << "missing or non-integer GGUF metadata: " << key << '\n';
        return false;
    }
    if (actual != expected) {
        std::cerr << "unexpected " << key << ": " << actual
                  << " (expected " << expected << ")\n";
        return false;
    }
    std::cout << key << '=' << actual << '\n';
    return true;
}

bool has_tensor(const ronin::gguf::File& file, const std::string& name) {
    for (const auto& tensor : file.tensors)
        if (tensor.name == name) return true;
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: qwen35-gguf-inspect MODEL.gguf\n";
        return 2;
    }

    std::string error;
    const auto file = ronin::gguf::read_file(argv[1], &error);
    if (!file) {
        std::cerr << "GGUF parse failed: " << error << '\n';
        return 10;
    }

    std::string architecture;
    if (!get_string(*file, "general.architecture", architecture) ||
        architecture != "qwen35") {
        std::cerr << "expected general.architecture=qwen35, got "
                  << (architecture.empty() ? "<missing>" : architecture) << '\n';
        return 11;
    }
    std::cout << "architecture=" << architecture << '\n';

    // Validate zero-copy views for every tensor, not just the names in the
    // architecture contract. The mapping remains read-only and no weights
    // are materialized or dequantized by this inspector.
    ronin::gguf::MappedFile mapping;
    if (!mapping.open_readonly(argv[1], &error)) {
        std::cerr << "GGUF mmap failed: " << error << '\n';
        return 12;
    }
    if (file->tensors.size() != file->tensor_count) {
        std::cerr << "GGUF tensor descriptor count mismatch\n";
        return 12;
    }
    std::unordered_map<std::uint32_t, std::uint64_t> type_counts;
    std::uint64_t mapped_payload_bytes = 0;
    for (const auto& tensor : file->tensors) {
        const auto view = ronin::gguf::map_tensor(*file, mapping, tensor, &error);
        if (!view) {
            std::cerr << "cannot map tensor " << tensor.name << ": " << error << '\n';
            return 12;
        }
        if (view->bytes > UINT64_MAX - mapped_payload_bytes) {
            std::cerr << "mapped tensor payload byte count overflow\n";
            return 12;
        }
        mapped_payload_bytes += view->bytes;
        ++type_counts[view->ggml_type];
    }
    std::cout << "mmap_tensor_views=" << file->tensors.size() << '\n'
              << "mapped_payload_bytes=" << mapped_payload_bytes << '\n';
    for (const auto& entry : type_counts)
        std::cout << "ggml_type_" << entry.first << "_tensor_count="
                  << entry.second << '\n';

    // Frozen Qwen3.5-4B text-backbone contract. The 3:1 schedule is
    // 24 recurrent Gated-DeltaNet layers plus 8 full-attention layers.
    const struct { const char* key; std::uint64_t value; } required[] = {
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
    for (const auto& item : required)
        if (!require_u64(*file, item.key, item.value)) return 12;

    double rms_eps = 0.0;
    if (!get_f64(*file, "qwen35.attention.layer_norm_rms_epsilon", rms_eps) ||
        std::fabs(rms_eps - 1e-6) > 1e-12) {
        std::cerr << "unexpected/missing RMSNorm epsilon\n";
        return 13;
    }
    std::cout << "qwen35.attention.layer_norm_rms_epsilon=" << rms_eps << '\n';

    const std::uint64_t layers = 32;
    const std::uint64_t interval = 4;
    std::uint64_t recurrent = 0;
    std::uint64_t full_attention = 0;
    for (std::uint64_t layer = 0; layer < layers; ++layer) {
        if ((layer + 1) % interval == 0) ++full_attention;
        else ++recurrent;
    }
    if (recurrent != 24 || full_attention != 8) return 14;
    std::cout << "layer_schedule=24:gated-delta-net,8:full-attention\n";

    if (!has_tensor(*file, "token_embd.weight") ||
        !has_tensor(*file, "output_norm.weight")) {
        std::cerr << "missing required embedding/output norm tensors\n";
        return 15;
    }

    std::uint64_t ffn_layers = 0;
    std::uint64_t recurrent_qkv_layers = 0;
    std::uint64_t full_attention_q_layers = 0;
    for (std::uint64_t layer = 0; layer < layers; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        if (!has_tensor(*file, prefix + "ffn_gate.weight") ||
            !has_tensor(*file, prefix + "ffn_up.weight") ||
            !has_tensor(*file, prefix + "ffn_down.weight") ||
            !has_tensor(*file, prefix + "attn_norm.weight")) {
            std::cerr << "missing core block tensor(s) at layer " << layer << '\n';
            return 16;
        }
        ++ffn_layers;
        if ((layer + 1) % interval == 0) {
            if (!has_tensor(*file, prefix + "attn_q.weight")) {
                std::cerr << "missing full-attention Q projection at layer "
                          << layer << '\n';
                return 17;
            }
            ++full_attention_q_layers;
        } else {
            if (!has_tensor(*file, prefix + "attn_qkv.weight")) {
                std::cerr << "missing Gated-DeltaNet QKV projection at layer "
                          << layer << '\n';
                return 18;
            }
            ++recurrent_qkv_layers;
        }
    }

    std::cout << "tensor_count=" << file->tensor_count << '\n'
              << "core_ffn_layers=" << ffn_layers << '\n'
              << "gated_deltanet_qkv_layers=" << recurrent_qkv_layers << '\n'
              << "full_attention_q_layers=" << full_attention_q_layers << '\n'
              << "gguf_alignment=" << file->alignment << '\n'
              << "qwen35_4b_gguf_contract=PASS\n";
    return 0;
}
