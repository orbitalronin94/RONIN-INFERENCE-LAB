#pragma once

#include "gguf_reader.h"

#include <cstddef>
#include <string>

namespace ronin::qwen35 {

// Dispatch a GGUF [K,N] matrix-vector projection by storage type:
// Q4_K (12), Q8_0 (8), or F32 (0). F32 input/output buffers are caller-owned.
bool linear_f32(const gguf::TensorView& weights, const float* input,
                float* output, bool force_scalar = false,
                std::string* error = nullptr);

bool linear_multi_f32(const gguf::TensorView* const* weights,
                      float* const* outputs, std::size_t matrix_count,
                      const float* input, bool force_scalar = false,
                      std::string* error = nullptr);

} // namespace ronin::qwen35
