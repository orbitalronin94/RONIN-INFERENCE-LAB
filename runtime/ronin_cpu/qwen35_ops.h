#pragma once

#include <cstddef>

namespace ronin::qwen35 {

// Scalar correctness paths. These define the numerical contract before SIMD
// dispatch is introduced. Return false for invalid dimensions or arguments.
bool rms_norm_f32(const float* input, const float* weight, float* output,
                  std::size_t width, float epsilon) noexcept;

bool swiglu_f32(const float* gate, const float* up, float* output,
                std::size_t width) noexcept;

} // namespace ronin::qwen35
