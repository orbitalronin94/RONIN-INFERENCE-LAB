#pragma once

#include "gguf_reader.h"

#include <cstddef>
#include <string>

namespace ronin::qwen35 {

// Q4_K GGUF matrix [K, N] times an F32 activation vector [K].
// The input is quantized to Q8_K once, then each output row is accumulated
// with the full-row AVX2/FMA kernel when available (scalar fallback otherwise).
// This is a single projection primitive, not a complete transformer layer.
bool q4k_dequantize_row_f32(const gguf::TensorView& weights, std::size_t row,
                           float* output, std::string* error = nullptr);

bool q4k_gemv_f32(const gguf::TensorView& weights, const float* input,
                  float* output, bool force_scalar = false,
                  std::string* error = nullptr);

// Executes several Q4_K projections sharing the same activation vector in one
// quantization and one parallel row loop. Every matrix must have the same K.
bool q4k_gemv_multi_f32(const gguf::TensorView* const* weights,
                        float* const* outputs, std::size_t matrix_count,
                        const float* input, bool force_scalar = false,
                        std::string* error = nullptr);

} // namespace ronin::qwen35
