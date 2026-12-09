#pragma once

#include "qwen35_model.h"

#include <cstddef>
#include <string>
#include <vector>

namespace ronin::qwen35 {

struct Qwen35RecurrentState {
    static constexpr std::size_t conv_channels = 8192;
    static constexpr std::size_t conv_kernel = 4;
    static constexpr std::size_t value_heads = 32;
    static constexpr std::size_t key_dim = 128;
    static constexpr std::size_t value_dim = 128;

    std::vector<float> conv_history;
    std::vector<float> delta_state;

    Qwen35RecurrentState();
    void reset();
};

// One token through a complete recurrent Qwen3.5 decoder block:
// attn RMSNorm -> QKV/Z/alpha/beta projections -> causal SSM conv + SiLU
// -> Gated DeltaNet state update -> gated RMSNorm -> output projection
// -> attention residual -> post-attention FFN -> FFN residual.
//
// layer_index must identify a Gated DeltaNet layer (not a full-attention layer).
bool recurrent_layer_step_f32(const Qwen35Model& model, std::size_t layer_index,
                              Qwen35RecurrentState& state,
                              const float* input, float* output,
                              bool force_scalar = false,
                              std::string* error = nullptr);

} // namespace ronin::qwen35
