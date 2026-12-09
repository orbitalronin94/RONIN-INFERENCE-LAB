#include "qwen35_session.h"

#include "qwen35_linear.h"
#include "qwen35_ops.h"
#include "qwen35_q4k_projection.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace ronin::qwen35 {
namespace {
constexpr std::size_t kHidden = 2560;
constexpr std::size_t kVocab = 248320;
constexpr float kRmsEpsilon = 1e-6f;
}

void Qwen35Session::reset() {
    for (auto& state : recurrent_states_) state.reset();
    for (auto& state : attention_states_) state.reset();
    tokens_seen_ = 0;
}

bool Qwen35Session::forward_token(const Qwen35Model& model, std::uint32_t token_id,
                                  std::vector<float>& logits,
                                  std::size_t max_context, bool force_scalar,
                                  std::string* error,
                                  std::vector<float>* final_hidden,
                                  std::vector<float>* layer_inputs) {
    auto fail = [&](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    if (!model.ready()) return fail("Qwen3.5 model registry is not ready");
    if (token_id >= kVocab) return fail("Qwen3.5 token ID is outside vocabulary");
    const auto* embeddings = model.find_tensor("token_embd.weight");
    const auto* output_norm = model.find_tensor("output_norm.weight");
    if (!embeddings || embeddings->ggml_type != 12 ||
        embeddings->dimensions.size() != 2 ||
        embeddings->dimensions[0] != kHidden ||
        embeddings->dimensions[1] != kVocab)
        return fail("Qwen3.5 tied embedding matrix has unexpected Q4_K shape");
    if (!output_norm || output_norm->ggml_type != 0 ||
        output_norm->dimensions.size() != 1 ||
        output_norm->dimensions[0] != kHidden ||
        output_norm->bytes != kHidden * sizeof(float))
        return fail("Qwen3.5 final output norm is missing or malformed");

    std::vector<float> hidden(kHidden);
    std::vector<float> next_hidden(kHidden);
    if (!q4k_dequantize_row_f32(*embeddings, token_id, hidden.data(), error))
        return false;

    if (layer_inputs) {
        layer_inputs->clear();
        layer_inputs->reserve(32 * kHidden);
    }
    const bool profile_enabled = std::getenv("RONIN_PROFILE") != nullptr;
    const auto layers_start = profile_enabled ? std::chrono::steady_clock::now()
                                               : std::chrono::steady_clock::time_point{};
    std::size_t recurrent_index = 0;
    std::size_t attention_index = 0;
    for (std::size_t layer = 0; layer < 32; ++layer) {
        if (layer_inputs)
            layer_inputs->insert(layer_inputs->end(), hidden.begin(), hidden.end());
        bool ok = false;
        if ((layer + 1) % 4 == 0) {
            ok = full_attention_layer_step_f32(
                model, layer, attention_states_[attention_index], hidden.data(),
                next_hidden.data(), max_context, force_scalar, error);
            ++attention_index;
        } else {
            ok = recurrent_layer_step_f32(
                model, layer, recurrent_states_[recurrent_index], hidden.data(),
                next_hidden.data(), force_scalar, error);
            ++recurrent_index;
        }
        if (!ok) return false;
        hidden.swap(next_hidden);
    }
    if (recurrent_index != recurrent_states_.size() ||
        attention_index != attention_states_.size())
        return fail("Qwen3.5 hybrid layer dispatch count mismatch");

    const double layers_ms = profile_enabled
        ? std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - layers_start).count() : 0.0;
    std::vector<float> normalized(kHidden);
    if (!rms_norm_f32(hidden.data(),
                      reinterpret_cast<const float*>(output_norm->data),
                      normalized.data(), kHidden, kRmsEpsilon))
        return fail("Qwen3.5 final RMSNorm failed");

    if (final_hidden) *final_hidden = normalized;

    logits.resize(kVocab);
    const auto output_start = profile_enabled ? std::chrono::steady_clock::now()
                                               : std::chrono::steady_clock::time_point{};
    if (!linear_f32(*embeddings, normalized.data(), logits.data(),
                    force_scalar, error))
        return false;
    if (profile_enabled) {
        const double output_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - output_start).count();
        std::cerr << "ronin_profile token=" << token_id
                  << " layers_ms=" << layers_ms
                  << " output_head_ms=" << output_ms
                  << " total_ms=" << (layers_ms + output_ms) << '\n';
    }
    for (float value : logits) {
        if (!std::isfinite(value))
            return fail("Qwen3.5 output head produced a non-finite logit");
    }
    ++tokens_seen_;
    if (error) error->clear();
    return true;
}

} // namespace ronin::qwen35
