#pragma once

#include <cstddef>

namespace ronin::qwen35 {

// Scalar correctness paths. These define the numerical contract before SIMD
// dispatch is introduced. Return false for invalid dimensions or arguments.
bool rms_norm_f32(const float* input, const float* weight, float* output,
                  std::size_t width, float epsilon) noexcept;

bool swiglu_f32(const float* gate, const float* up, float* output,
                std::size_t width) noexcept;

// One-token scalar Gated DeltaNet recurrence for already-expanded Q/K heads.
// State layout: [value_head][key_dim][value_dim]. gate_log_decay must be <= 0;
// beta is already sigmoid-activated. q/k are expected to be L2-normalized.
bool causal_depthwise_conv1d_step_f32(
    const float* input, const float* weights, float* history, float* output,
    std::size_t channels, std::size_t kernel_size) noexcept;

bool gated_delta_net_step_f32(
    const float* query, const float* key, const float* value,
    const float* gate_log_decay, const float* beta,
    float* state, float* output,
    std::size_t value_heads, std::size_t key_dim, std::size_t value_dim,
    float query_scale) noexcept;

} // namespace ronin::qwen35
