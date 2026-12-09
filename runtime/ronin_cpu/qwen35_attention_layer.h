#pragma once

#include "qwen35_model.h"

#include <cstddef>
#include <string>
#include <vector>

namespace ronin::qwen35 {

struct Qwen35AttentionState {
    static constexpr std::size_t kv_heads = 4;
    static constexpr std::size_t head_dim = 256;
    std::vector<float> keys;
    std::vector<float> values;
    std::size_t token_count = 0;
    void reset();
};

// One token through a Qwen3.5 full-attention block (layers 3,7,...,31).
// Implements per-head Q/G split, Q/K RMSNorm, text-position partial RoPE,
// GQA KV cache, causal softmax, sigmoid query gate, output projection,
// attention residual and the post-attention FFN residual.
bool full_attention_layer_step_f32(
    const Qwen35Model& model, std::size_t layer_index,
    Qwen35AttentionState& state, const float* input, float* output,
    std::size_t max_context = 4096, bool force_scalar = false,
    std::string* error = nullptr);

} // namespace ronin::qwen35
