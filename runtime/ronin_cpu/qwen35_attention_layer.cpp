#include "qwen35_attention_layer.h"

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
#include <limits>
#include <string>
#include <vector>

namespace ronin::qwen35 {
namespace {
constexpr std::size_t kHidden = 2560;
constexpr std::size_t kQueryHeads = 16;
constexpr std::size_t kKvHeads = 4;
constexpr std::size_t kHeadDim = 256;
constexpr std::size_t kQueryGateWidth = kQueryHeads * kHeadDim * 2;
constexpr std::size_t kKvWidth = kKvHeads * kHeadDim;
constexpr std::size_t kRotaryDim = 64;
constexpr float kRmsEpsilon = 1e-6f;
constexpr double kRopeTheta = 1.0e7;
constexpr float kAttentionScale = 1.0f / 16.0f;

const gguf::TensorView* find(const Qwen35Model& model, const std::string& name) {
    return model.find_tensor(name);
}

bool vector_f32(const gguf::TensorView* t, std::size_t width) {
    return t && t->data && t->ggml_type == 0 &&
           t->dimensions.size() == 1 && t->dimensions[0] == width &&
           t->bytes == width * sizeof(float);
}

bool matrix(const gguf::TensorView* t, std::size_t k, std::size_t n) {
    return t && t->data && t->dimensions.size() == 2 &&
           t->dimensions[0] == k && t->dimensions[1] == n &&
           (t->ggml_type == 0 || t->ggml_type == 8 || t->ggml_type == 12);
}

float sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

// Qwen3.5 uses the split-half rotate_half convention. Only the first 64
// dimensions of each 256-wide head are rotated for text positions.
void apply_text_rope(float* x, std::size_t width, std::size_t position) noexcept {
    for (std::size_t i = 0; i < kRotaryDim / 2; ++i) {
        const double exponent = static_cast<double>(2 * i) /
                                static_cast<double>(kRotaryDim);
        const double angle = static_cast<double>(position) *
                             std::pow(kRopeTheta, -exponent);
        const float cosine = static_cast<float>(std::cos(angle));
        const float sine = static_cast<float>(std::sin(angle));
        const float first = x[i];
        const float second = x[i + kRotaryDim / 2];
        x[i] = first * cosine - second * sine;
        x[i + kRotaryDim / 2] = second * cosine + first * sine;
    }
    (void)width;
}

} // namespace

void Qwen35AttentionState::reset() {
    keys.clear();
    values.clear();
    token_count = 0;
}

bool full_attention_layer_step_f32(
    const Qwen35Model& model, std::size_t layer_index,
    Qwen35AttentionState& state, const float* input, float* output,
    std::size_t max_context, bool force_scalar, std::string* error) {
    auto fail = [&](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    if (!model.ready()) return fail("Qwen3.5 model registry is not ready");
    if (!input || !output) return fail("null full-attention input/output");
    if (layer_index >= 32 || (layer_index + 1) % 4 != 0)
        return fail("requested Qwen3.5 layer is not a full-attention layer");
    if (max_context == 0 || state.token_count >= max_context)
        return fail("full-attention KV cache reached max_context");
    const std::size_t cache_elements = state.token_count * kKvWidth;
    if (state.keys.size() != cache_elements || state.values.size() != cache_elements)
        return fail("Qwen3.5 full-attention KV cache has invalid dimensions");

    const std::string prefix = "blk." + std::to_string(layer_index) + ".";
    const auto* attn_norm = find(model, prefix + "attn_norm.weight");
    const auto* q_weights = find(model, prefix + "attn_q.weight");
    const auto* k_weights = find(model, prefix + "attn_k.weight");
    const auto* v_weights = find(model, prefix + "attn_v.weight");
    const auto* q_norm = find(model, prefix + "attn_q_norm.weight");
    const auto* k_norm = find(model, prefix + "attn_k_norm.weight");
    const auto* out_weights = find(model, prefix + "attn_output.weight");
    const auto* post_norm = find(model, prefix + "post_attention_norm.weight");
    const auto* ffn_gate = find(model, prefix + "ffn_gate.weight");
    const auto* ffn_up = find(model, prefix + "ffn_up.weight");
    const auto* ffn_down = find(model, prefix + "ffn_down.weight");

    if (!vector_f32(attn_norm, kHidden) || !vector_f32(q_norm, kHeadDim) ||
        !vector_f32(k_norm, kHeadDim) || !vector_f32(post_norm, kHidden))
        return fail("missing/malformed F32 norm in full-attention layer");
    if (!matrix(q_weights, kHidden, kQueryGateWidth) ||
        !matrix(k_weights, kHidden, kKvWidth) ||
        !matrix(v_weights, kHidden, kKvWidth) ||
        !matrix(out_weights, kQueryHeads * kHeadDim, kHidden) ||
        !ffn_gate || !ffn_up || !ffn_down)
        return fail("missing/malformed full-attention projection tensor");

    std::vector<float> normalized(kHidden);
    std::vector<float> qg(kQueryGateWidth);
    std::vector<float> k(kKvWidth);
    std::vector<float> v(kKvWidth);
    std::vector<float> query(kQueryHeads * kHeadDim);
    std::vector<float> gate(query.size());
    std::vector<float> attention(query.size(), 0.0f);
    std::vector<float> attention_output(kHidden);
    std::vector<float> attention_residual(kHidden);
    std::vector<float> scores(state.token_count + 1);

    const bool profile_enabled = std::getenv("RONIN_PROFILE") != nullptr;
    const auto projection_start = profile_enabled ? std::chrono::steady_clock::now()
                                                   : std::chrono::steady_clock::time_point{};
    if (!rms_norm_f32(input, reinterpret_cast<const float*>(attn_norm->data),
                      normalized.data(), kHidden, kRmsEpsilon))
        return fail("full-attention input RMSNorm failed");
    if (q_weights->ggml_type == 12 && k_weights->ggml_type == 12 &&
        v_weights->ggml_type == 12) {
        const gguf::TensorView* shared_weights[] = {
            q_weights, k_weights, v_weights
        };
        float* shared_outputs[] = {qg.data(), k.data(), v.data()};
        if (!q4k_gemv_multi_f32(shared_weights, shared_outputs, 3,
                               normalized.data(), force_scalar, error))
            return false;
    } else {
        if (!linear_f32(*q_weights, normalized.data(), qg.data(), force_scalar, error) ||
            !linear_f32(*k_weights, normalized.data(), k.data(), force_scalar, error) ||
            !linear_f32(*v_weights, normalized.data(), v.data(), force_scalar, error))
            return false;
    }

    const double projections_ms = profile_enabled
        ? std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - projection_start).count() : 0.0;
    const auto attention_start = profile_enabled ? std::chrono::steady_clock::now()
                                                  : std::chrono::steady_clock::time_point{};
    // Q projection is packed [Q_head | G_head] for each head, not [all Q | all G].
    const float* q_norm_weights = reinterpret_cast<const float*>(q_norm->data);
    const float* k_norm_weights = reinterpret_cast<const float*>(k_norm->data);
    for (std::size_t head = 0; head < kQueryHeads; ++head) {
        const float* packed = qg.data() + head * 2 * kHeadDim;
        float* q = query.data() + head * kHeadDim;
        float* g = gate.data() + head * kHeadDim;
        if (!rms_norm_f32(packed, q_norm_weights, q, kHeadDim, kRmsEpsilon))
            return fail("full-attention Q RMSNorm failed");
        std::copy(packed + kHeadDim, packed + 2 * kHeadDim, g);
        apply_text_rope(q, kHeadDim, state.token_count);
    }
    for (std::size_t head = 0; head < kKvHeads; ++head) {
        float* key = k.data() + head * kHeadDim;
        if (!rms_norm_f32(key, k_norm_weights, key, kHeadDim, kRmsEpsilon))
            return fail("full-attention K RMSNorm failed");
        apply_text_rope(key, kHeadDim, state.token_count);
    }

    state.keys.insert(state.keys.end(), k.begin(), k.end());
    state.values.insert(state.values.end(), v.begin(), v.end());
    ++state.token_count;

    for (std::size_t q_head = 0; q_head < kQueryHeads; ++q_head) {
        const std::size_t kv_head = q_head / (kQueryHeads / kKvHeads);
        const float* q = query.data() + q_head * kHeadDim;
        for (std::size_t token = 0; token < state.token_count; ++token) {
            const float* key = state.keys.data() + token * kKvWidth + kv_head * kHeadDim;
            float dot = 0.0f;
            for (std::size_t d = 0; d < kHeadDim; ++d)
                dot += q[d] * key[d];
            scores[token] = dot * kAttentionScale;
        }
        const float max_score = *std::max_element(scores.begin(), scores.end());
        float denominator = 0.0f;
        for (std::size_t token = 0; token < state.token_count; ++token) {
            scores[token] = std::exp(scores[token] - max_score);
            denominator += scores[token];
        }
        if (!(denominator > 0.0f) || !std::isfinite(denominator))
            return fail("full-attention softmax denominator is invalid");
        float* out = attention.data() + q_head * kHeadDim;
        for (std::size_t token = 0; token < state.token_count; ++token) {
            const float probability = scores[token] / denominator;
            const float* value = state.values.data() + token * kKvWidth + kv_head * kHeadDim;
            for (std::size_t d = 0; d < kHeadDim; ++d)
                out[d] += probability * value[d];
        }
        const float* g = gate.data() + q_head * kHeadDim;
        for (std::size_t d = 0; d < kHeadDim; ++d)
            out[d] *= sigmoid(g[d]);
    }

    const double attention_ms = profile_enabled
        ? std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - attention_start).count() : 0.0;
    const auto output_projection_start = profile_enabled ? std::chrono::steady_clock::now()
                                                          : std::chrono::steady_clock::time_point{};
    if (!linear_f32(*out_weights, attention.data(), attention_output.data(),
                    force_scalar, error))
        return false;
    const double output_projection_ms = profile_enabled
        ? std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - output_projection_start).count() : 0.0;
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
        std::cerr << "attention_profile layer=" << layer_index
                  << " projections_ms=" << projections_ms
                  << " attention_ms=" << attention_ms
                  << " output_projection_ms=" << output_projection_ms
                  << " ffn_ms=" << ffn_ms << '\n';
    }
    if (error) error->clear();
    return true;
}

} // namespace ronin::qwen35
