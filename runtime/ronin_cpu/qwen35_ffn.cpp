#include "qwen35_ffn.h"

#include "qwen35_ops.h"
#include "qwen35_linear.h"
#include "qwen35_q4k_projection.h"

#include <cstddef>
#include <vector>

namespace ronin::qwen35 {
namespace {

bool valid_q4k_matrix(const gguf::TensorView& tensor,
                      std::size_t input_width, std::size_t output_width) {
    return tensor.data != nullptr && tensor.ggml_type == 12 &&
           tensor.dimensions.size() == 2 &&
           tensor.dimensions[0] == input_width &&
           tensor.dimensions[1] == output_width;
}

} // namespace

bool ffn_block_f32(const gguf::TensorView& post_attention_norm,
                   const gguf::TensorView& gate_weights,
                   const gguf::TensorView& up_weights,
                   const gguf::TensorView& down_weights,
                   const float* post_attention_residual,
                   float* output, bool force_scalar, std::string* error) {
    auto fail = [&](const char* message) {
        if (error) *error = message;
        return false;
    };
    if (!post_attention_residual || !output)
        return fail("null Qwen3.5 FFN activation/output");
    if (post_attention_norm.data == nullptr ||
        post_attention_norm.ggml_type != 0 ||
        post_attention_norm.dimensions.size() != 1)
        return fail("post-attention norm must be a one-dimensional F32 tensor");

    const std::size_t hidden = static_cast<std::size_t>(post_attention_norm.dimensions[0]);
    if (hidden == 0) return fail("Qwen3.5 FFN hidden width is zero");
    if (gate_weights.dimensions.size() != 2 || up_weights.dimensions.size() != 2 ||
        down_weights.dimensions.size() != 2)
        return fail("Qwen3.5 FFN projections must be two-dimensional");

    const std::size_t intermediate = static_cast<std::size_t>(gate_weights.dimensions[1]);
    if (intermediate == 0 ||
        !valid_q4k_matrix(gate_weights, hidden, intermediate) ||
        !valid_q4k_matrix(up_weights, hidden, intermediate) ||
        !valid_q4k_matrix(down_weights, intermediate, hidden))
        return fail("Qwen3.5 FFN Q4_K projection dimensions/types do not match");

    std::vector<float> normalized(hidden);
    std::vector<float> gate(intermediate);
    std::vector<float> up(intermediate);
    std::vector<float> activated(intermediate);
    std::vector<float> projected(hidden);

    if (!rms_norm_f32(post_attention_residual,
                      reinterpret_cast<const float*>(post_attention_norm.data),
                      normalized.data(), hidden, 1e-6f))
        return fail("Qwen3.5 FFN RMSNorm failed");
    if (gate_weights.ggml_type == 12 && up_weights.ggml_type == 12) {
        const gguf::TensorView* shared_weights[] = {&gate_weights, &up_weights};
        float* shared_outputs[] = {gate.data(), up.data()};
        if (!q4k_gemv_multi_f32(shared_weights, shared_outputs, 2,
                               normalized.data(), force_scalar, error))
            return false;
    } else {
        if (!linear_f32(gate_weights, normalized.data(), gate.data(),
                        force_scalar, error))
            return false;
        if (!linear_f32(up_weights, normalized.data(), up.data(),
                        force_scalar, error))
            return false;
    }
    if (!swiglu_f32(gate.data(), up.data(), activated.data(), intermediate))
        return fail("Qwen3.5 FFN SwiGLU failed");
    if (!linear_f32(down_weights, activated.data(), projected.data(),
                      force_scalar, error))
        return false;

    for (std::size_t i = 0; i < hidden; ++i)
        output[i] = post_attention_residual[i] + projected[i];
    if (error) error->clear();
    return true;
}

} // namespace ronin::qwen35
