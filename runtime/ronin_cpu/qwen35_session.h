#pragma once

#include "qwen35_attention_layer.h"
#include "qwen35_model.h"
#include "qwen35_recurrent_layer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ronin::qwen35 {

class Qwen35Session {
public:
    Qwen35Session() = default;
    Qwen35Session(const Qwen35Session&) = delete;
    Qwen35Session& operator=(const Qwen35Session&) = delete;

    void reset();
    std::size_t tokens_seen() const noexcept { return tokens_seen_; }

    // One autoregressive text token through all 32 hybrid decoder blocks,
    // final RMSNorm and tied Q4_K embedding/output matrix.
    bool forward_token(const Qwen35Model& model, std::uint32_t token_id,
                       std::vector<float>& logits,
                       std::size_t max_context = 4096,
                       bool force_scalar = false,
                       std::string* error = nullptr,
                       std::vector<float>* final_hidden = nullptr,
                       std::vector<float>* layer_inputs = nullptr);

private:
    std::array<Qwen35RecurrentState, 24> recurrent_states_;
    std::array<Qwen35AttentionState, 8> attention_states_;
    std::size_t tokens_seen_ = 0;
};

} // namespace ronin::qwen35
