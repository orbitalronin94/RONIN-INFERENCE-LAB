#include "qwen35_ops.h"

#include <cmath>

namespace ronin::qwen35 {

bool rms_norm_f32(const float* input, const float* weight, float* output,
                  std::size_t width, float epsilon) noexcept {
    if (!input || !weight || !output || width == 0 ||
        !std::isfinite(epsilon) || epsilon <= 0.0f) return false;

    // Keep accumulation order and precision explicit for GGML parity tests.
    float sum_squares = 0.0f;
    for (std::size_t i = 0; i < width; ++i)
        sum_squares += input[i] * input[i];
    const float mean_square = sum_squares / static_cast<float>(width);
    const float scale = 1.0f / std::sqrt(mean_square + epsilon);
    for (std::size_t i = 0; i < width; ++i)
        output[i] = input[i] * scale * weight[i];
    return true;
}

bool swiglu_f32(const float* gate, const float* up, float* output,
                std::size_t width) noexcept {
    if (!gate || !up || !output || width == 0) return false;
    for (std::size_t i = 0; i < width; ++i) {
        const float x = gate[i];
        // Numerically stable SiLU(x) = x * sigmoid(x).
        const float silu = x >= 0.0f
            ? x / (1.0f + std::exp(-x))
            : x * std::exp(x) / (1.0f + std::exp(x));
        output[i] = silu * up[i];
    }
    return true;
}

} // namespace ronin::qwen35
