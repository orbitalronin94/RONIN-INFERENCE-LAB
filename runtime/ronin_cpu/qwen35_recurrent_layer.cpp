#include "qwen35_recurrent_layer.h"

#include "qwen35_ffn.h"
#include "qwen35_linear.h"
#include "qwen35_ops.h"
#include "qwen35_q4k_projection.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <cstddef>
#include <string>
#include <vector>

namespace ronin::qwen35 {
namespace {

constexpr std::size_t kHidden = 2560;
constexpr std::size_t kKeyHeads = 16;
constexpr std::size_t kKeyDim = 128;
constexpr std::size_t kValueHeads = 32;
constexpr std::size_t kValueDim = 128;
constexpr std::size_t kQkvWidth = 8192;
constexpr std::size_t kGateWidth = 4096;
constexpr std::size_t kGateRank = 32;
constexpr float kRmsEpsilon = 1e-6f;

const gguf::TensorView* find(const Qwen35Model& model, const std::string& name) {
    return model.find_tensor(name);
}

bool is_linear_matrix(const gguf::TensorView* tensor,
                       std::size_t input_width, std::size_t output_width) {
    return tensor && tensor->data && tensor->dimensions.size() == 2 &&
           tensor->dimensions[0] == input_width &&
           tensor->dimensions[1] == output_width &&
           (tensor->ggml_type == 0 || tensor->ggml_type == 8 ||
            tensor->ggml_type == 12);
}

bool is_f32_vector(const gguf::TensorView* tensor, std::size_t length) {
    return tensor && tensor->data && tensor->ggml_type == 0 &&
           tensor->dimensions.size() == 1 && tensor->dimensions[0] == length;
}

float sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

float softplus(float x) noexcept {
    return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x)));
}

float silu(float x) noexcept {
    return x * sigmoid(x);
}

void l2_normalize_head(const float* input, float* output,
                       std::size_t width, float epsilon) noexcept {
    float sum_squares = 0.0f;
    for (std::size_t i = 0; i < width; ++i)
        sum_squares += input[i] * input[i];
    const float inverse_norm = 1.0f / std::sqrt(sum_squares + epsilon);
    for (std::size_t i = 0; i < width; ++i)
        output[i] = input[i] * inverse_norm;
}

} // namespace

Qwen35RecurrentState::Qwen35RecurrentState()
    : conv_history(conv_channels * (conv_kernel - 1), 0.0f),
      delta_state(value_heads * key_dim * value_dim, 0.0f) {}

void Qwen35RecurrentState::reset() {
    std::fill(conv_history.begin(), conv_history.end(), 0.0f);
    std::fill(delta_state.begin(), delta_state.end(), 0.0f);
}

bool recurrent_layer_step_f32(const Qwen35Model& model, std::size_t layer_index,
                              Qwen35RecurrentState& state,
                              const float* input, float* output,
                              bool force_scalar, std::string* error) {
    auto fail = [&](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    if (!model.ready()) return fail("Qwen3.5 model registry is not ready");
    if (!input || !output) return fail("null recurrent-layer input/output");
    if (layer_index >= 32 || (layer_index + 1) % 4 == 0)
        return fail("requested Qwen3.5 layer is not a recurrent Gated DeltaNet layer");
    if (state.conv_history.size() != Qwen35RecurrentState::conv_channels *
                                    (Qwen35RecurrentState::conv_kernel - 1) ||
        state.delta_state.size() != Qwen35RecurrentState::value_heads *
                                    Qwen35RecurrentState::key_dim *
                                    Qwen35RecurrentState::value_dim)
        return fail("Qwen3.5 recurrent state has invalid dimensions");

    const std::string prefix = "blk." + std::to_string(layer_index) + ".";
    const auto* attn_norm = find(model, prefix + "attn_norm.weight");
    const auto* qkv_weights = find(model, prefix + "attn_qkv.weight");
    const auto* z_weights = find(model, prefix + "attn_gate.weight");
    const auto* alpha_weights = find(model, prefix + "ssm_alpha.weight");
    const auto* beta_weights = find(model, prefix + "ssm_beta.weight");
    const auto* conv_weights = find(model, prefix + "ssm_conv1d.weight");
    const auto* dt_bias = find(model, prefix + "ssm_dt.bias");
    const auto* a_values = find(model, prefix + "ssm_a");
    const auto* ssm_norm = find(model, prefix + "ssm_norm.weight");
    const auto* ssm_out = find(model, prefix + "ssm_out.weight");
    const auto* post_norm = find(model, prefix + "post_attention_norm.weight");
    const auto* ffn_gate = find(model, prefix + "ffn_gate.weight");
    const auto* ffn_up = find(model, prefix + "ffn_up.weight");
    const auto* ffn_down = find(model, prefix + "ffn_down.weight");

    if (!is_linear_matrix(qkv_weights, kHidden, kQkvWidth) ||
        !is_linear_matrix(z_weights, kHidden, kGateWidth) ||
        !is_linear_matrix(alpha_weights, kHidden, kGateRank) ||
        !is_linear_matrix(beta_weights, kHidden, kGateRank) ||
        !is_linear_matrix(ssm_out, kGateWidth, kHidden) ||
        !post_norm || !ffn_gate || !ffn_up || !ffn_down)
        return fail("missing or malformed recurrent/FFN projection tensor");
    if (!is_f32_vector(attn_norm, kHidden) ||
        !is_f32_vector(post_norm, kHidden) ||
        !is_f32_vector(dt_bias, kGateRank) ||
        !is_f32_vector(a_values, kGateRank) ||
        !is_f32_vector(ssm_norm, kValueDim))
        return fail("missing or malformed F32 norm/gate vector in recurrent layer");
    if (!conv_weights || conv_weights->ggml_type != 0 ||
        conv_weights->dimensions.size() != 2 ||
        conv_weights->dimensions[0] != Qwen35RecurrentState::conv_kernel ||
        conv_weights->dimensions[1] != Qwen35RecurrentState::conv_channels)
        return fail("recurrent SSM convolution tensor must be F32 [4,8192]");

    std::vector<float> normalized(kHidden);
    std::vector<float> qkv(kQkvWidth);
    std::vector<float> z(kGateWidth);
    std::vector<float> alpha(kGateRank);
    std::vector<float> beta_logits(kGateRank);
    std::vector<float> conv_output(kQkvWidth);
    std::vector<float> query(kGateWidth);
    std::vector<float> key(kGateWidth);
    std::vector<float> value(kGateWidth);
    std::vector<float> gate(kValueHeads);
    std::vector<float> beta(kValueHeads);
    std::vector<float> delta_output(kGateWidth);
    std::vector<float> gated_normalized(kGateWidth);
    std::vector<float> attention_output(kHidden);
    std::vector<float> attention_residual(kHidden);

    const bool profile_enabled = std::getenv("RONIN_PROFILE") != nullptr;
    const auto projection_start = profile_enabled ? std::chrono::steady_clock::now()
                                                   : std::chrono::steady_clock::time_point{};
    if (!rms_norm_f32(input, reinterpret_cast<const float*>(attn_norm->data),
                      normalized.data(), kHidden, kRmsEpsilon))
        return fail("recurrent layer attention RMSNorm failed");
    if (qkv_weights->ggml_type == 12 && z_weights->ggml_type == 12 &&
        alpha_weights->ggml_type == 12 && beta_weights->ggml_type == 12) {
        const gguf::TensorView* shared_weights[] = {
            qkv_weights, z_weights, alpha_weights, beta_weights
        };
        float* shared_outputs[] = {
            qkv.data(), z.data(), alpha.data(), beta_logits.data()
        };
        if (!q4k_gemv_multi_f32(shared_weights, shared_outputs, 4,
                               normalized.data(), force_scalar, error))
            return false;
    } else {
        if (!linear_f32(*qkv_weights, normalized.data(), qkv.data(), force_scalar, error) ||
            !linear_f32(*z_weights, normalized.data(), z.data(), force_scalar, error) ||
            !linear_f32(*alpha_weights, normalized.data(), alpha.data(), force_scalar, error) ||
            !linear_f32(*beta_weights, normalized.data(), beta_logits.data(), force_scalar, error))
            return false;
    }

    const double projections_ms = profile_enabled
        ? std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - projection_start).count() : 0.0;
    const auto recurrence_start = profile_enabled ? std::chrono::steady_clock::now()
                                                   : std::chrono::steady_clock::time_point{};
    if (!causal_depthwise_conv1d_step_f32(
            qkv.data(), reinterpret_cast<const float*>(conv_weights->data),
            state.conv_history.data(), conv_output.data(), kQkvWidth,
            Qwen35RecurrentState::conv_kernel))
        return fail("recurrent layer causal SSM convolution failed");

    // Conv channels are laid out as [Q:16x128][K:16x128][V:32x128].
    const std::size_t q_width = kKeyHeads * kKeyDim;
    const std::size_t v_offset = 2 * q_width;
    // GGML's Gated DeltaNet maps value head h to key head h % H_k.
    // With 32 value heads and 16 key heads this tiles the key-head sequence twice.
    for (std::size_t value_head = 0; value_head < kValueHeads; ++value_head) {
        const std::size_t key_head = value_head % kKeyHeads;
        const float* q_head = conv_output.data() + key_head * kKeyDim;
        const float* k_head = conv_output.data() + q_width + key_head * kKeyDim;
        float q_normalized[kKeyDim];
        float k_normalized[kKeyDim];
        l2_normalize_head(q_head, q_normalized, kKeyDim, kRmsEpsilon);
        l2_normalize_head(k_head, k_normalized, kKeyDim, kRmsEpsilon);
        std::copy(q_normalized, q_normalized + kKeyDim,
                  query.data() + value_head * kKeyDim);
        std::copy(k_normalized, k_normalized + kKeyDim,
                  key.data() + value_head * kKeyDim);
    }
    std::copy(conv_output.begin() + static_cast<std::ptrdiff_t>(v_offset),
              conv_output.end(), value.begin());

    for (std::size_t head = 0; head < kValueHeads; ++head) {
        const float decay_scale = reinterpret_cast<const float*>(a_values->data)[head];
        if (!std::isfinite(decay_scale) || decay_scale > 0.0f)
            return fail("Qwen3.5 ssm_a must contain finite non-positive decay scales");
        gate[head] = decay_scale * softplus(alpha[head] +
            reinterpret_cast<const float*>(dt_bias->data)[head]);
        beta[head] = sigmoid(beta_logits[head]);
    }

    if (!gated_delta_net_step_f32(
            query.data(), key.data(), value.data(), gate.data(), beta.data(),
            state.delta_state.data(), delta_output.data(),
            kValueHeads, kKeyDim, kValueDim, 1.0f / std::sqrt(static_cast<float>(kKeyDim))))
        return fail("Gated DeltaNet recurrent state update failed");

    const double recurrence_ms = profile_enabled
        ? std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - recurrence_start).count() : 0.0;
    const auto ssm_output_start = profile_enabled ? std::chrono::steady_clock::now()
                                                   : std::chrono::steady_clock::time_point{};
    const float* ssm_norm_weights = reinterpret_cast<const float*>(ssm_norm->data);
    for (std::size_t head = 0; head < kValueHeads; ++head) {
        const std::size_t offset = head * kValueDim;
        if (!rms_norm_f32(delta_output.data() + offset, ssm_norm_weights,
                          gated_normalized.data() + offset, kValueDim, kRmsEpsilon))
            return fail("Gated DeltaNet output RMSNorm failed");
        for (std::size_t i = 0; i < kValueDim; ++i)
            gated_normalized[offset + i] *= silu(z[offset + i]);
    }

    const double ssm_norm_gate_ms = profile_enabled
        ? std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ssm_output_start).count() : 0.0;
    const auto ssm_projection_start = profile_enabled ? std::chrono::steady_clock::now()
                                                       : std::chrono::steady_clock::time_point{};
    if (!linear_f32(*ssm_out, gated_normalized.data(), attention_output.data(),
                    force_scalar, error))
        return false;
    const double ssm_projection_ms = profile_enabled
        ? std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ssm_projection_start).count() : 0.0;
    for (std::size_t i = 0; i < kHidden; ++i)
        attention_residual[i] = input[i] + attention_output[i];

    const auto ffn_start = profile_enabled ? std::chrono::steady_clock::now()
                                           : std::chrono::steady_clock::time_point{};
    if (!ffn_block_f32(*post_norm, *ffn_gate, *ffn_up, *ffn_down,
                       attention_residual.data(), output, force_scalar, error))
        return false;
    if (profile_enabled) {
        const double ffn_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ffn_start).count();
        std::cerr << "recurrent_profile layer=" << layer_index
                  << " projections_ms=" << projections_ms
                  << " recurrence_ms=" << recurrence_ms
                  << " ssm_norm_gate_ms=" << ssm_norm_gate_ms
                  << " ssm_projection_ms=" << ssm_projection_ms
                  << " ffn_ms=" << ffn_ms << '\n';
    }
    if (error) error->clear();
    return true;
}

} // namespace ronin::qwen35
