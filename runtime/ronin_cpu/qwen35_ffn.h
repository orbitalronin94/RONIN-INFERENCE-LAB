#pragma once

#include "gguf_reader.h"

#include <string>

namespace ronin::qwen35 {

// One complete post-attention FFN subgraph:
// RMSNorm -> Q4_K gate/up projections -> SwiGLU -> Q4_K down projection
// -> residual add. Attention/DeltaNet is deliberately outside this function.
bool ffn_block_f32(const gguf::TensorView& post_attention_norm,
                   const gguf::TensorView& gate_weights,
                   const gguf::TensorView& up_weights,
                   const gguf::TensorView& down_weights,
                   const float* post_attention_residual,
                   float* output, bool force_scalar = false,
                   std::string* error = nullptr);

} // namespace ronin::qwen35
