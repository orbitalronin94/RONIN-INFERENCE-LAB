#include "qwen35_ops.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}
bool close(float a, float b, float tolerance = 2e-6f) {
    return std::fabs(a - b) <= tolerance * (1.0f + std::fabs(b));
}
}

int main() {
    using ronin::qwen35::rms_norm_f32;
    using ronin::qwen35::swiglu_f32;
    using ronin::qwen35::gated_delta_net_step_f32;
    using ronin::qwen35::causal_depthwise_conv1d_step_f32;

    {
        const float x[] = {2.0f, 2.0f, 2.0f, 2.0f};
        const float w[] = {1.0f, 0.5f, 2.0f, -1.0f};
        float y[4]{};
        require(rms_norm_f32(x, w, y, 4, 1e-6f), "RMSNorm accepts valid input");
        const float scale = 1.0f / std::sqrt(4.0f + 1e-6f);
        for (int i = 0; i < 4; ++i)
            require(close(y[i], x[i] * scale * w[i]), "RMSNorm numeric result");
    }
    {
        const float x[] = {0.0f, 0.0f, 0.0f};
        const float w[] = {1.0f, 2.0f, 3.0f};
        float y[3] = {1.0f, 1.0f, 1.0f};
        require(rms_norm_f32(x, w, y, 3, 1e-6f), "RMSNorm zero vector");
        for (float value : y) require(value == 0.0f, "RMSNorm zero remains zero");
    }
    {
        const float gate[] = {0.0f, 1.0f, -1.0f, 80.0f, -80.0f};
        const float up[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        float y[5]{};
        require(swiglu_f32(gate, up, y, 5), "SwiGLU accepts valid input");
        require(y[0] == 0.0f, "SwiGLU zero gate");
        require(close(y[1], (1.0f / (1.0f + std::exp(-1.0f))) * 2.0f),
                "SwiGLU positive gate");
        require(close(y[2], (-1.0f / (1.0f + std::exp(1.0f))) * 3.0f),
                "SwiGLU negative gate");
        require(std::isfinite(y[3]) && std::isfinite(y[4]), "SwiGLU extreme finite inputs");
    }
    {
        const float input[] = {3.0f};
        const float weights[] = {1.0f, 10.0f, 100.0f};
        float history[] = {1.0f, 2.0f};
        float output[] = {0.0f};
        require(causal_depthwise_conv1d_step_f32(
                    input, weights, history, output, 1, 3),
                "causal depthwise convolution accepts valid step");
        require(close(output[0], 321.0f, 1e-6f),
                "causal convolution uses oldest-to-newest history");
        require(history[0] == 2.0f && history[1] == 3.0f,
                "causal convolution advances history");
        const float next_input[] = {4.0f};
        require(causal_depthwise_conv1d_step_f32(
                    next_input, weights, history, output, 1, 3),
                "causal convolution accepts next token");
        require(close(output[0], 432.0f, 1e-6f),
                "causal convolution preserves token order");
    }
    {
        const float q[] = {1.0f, 0.0f};
        const float k[] = {0.0f, 1.0f};
        const float v[] = {5.0f, 6.0f};
        const float log_decay[] = {std::log(0.5f)};
        const float beta[] = {0.25f};
        float state[] = {1.0f, 2.0f, 3.0f, 4.0f};
        float output[] = {0.0f, 0.0f};
        require(gated_delta_net_step_f32(q, k, v, log_decay, beta,
                                         state, output, 1, 2, 2, 1.0f),
                "Gated DeltaNet accepts valid single-head step");
        require(close(state[0], 0.5f) && close(state[1], 1.0f) &&
                close(state[2], 2.375f) && close(state[3], 3.0f),
                "Gated DeltaNet recurrent state update");
        require(close(output[0], 0.5f) && close(output[1], 1.0f),
                "Gated DeltaNet reads updated state");
        const float positive_gate[] = {0.01f};
        require(!gated_delta_net_step_f32(q, k, v, positive_gate, beta,
                                          state, output, 1, 2, 2, 1.0f),
                "Gated DeltaNet rejects positive log-decay");
    }
    {
        constexpr std::size_t heads = 4;
        constexpr std::size_t key_dim = 8;
        constexpr std::size_t value_dim = 8;
        std::mt19937 rng(0xD371A7u);
        std::uniform_real_distribution<float> activation(-0.5f, 0.5f);
        std::uniform_real_distribution<float> decay_dist(-1.5f, -0.05f);
        std::uniform_real_distribution<float> beta_dist(0.05f, 0.95f);
        std::vector<float> q(heads * key_dim), k(heads * key_dim);
        std::vector<float> v(heads * value_dim), log_decay(heads), beta(heads);
        std::vector<float> expected_state(heads * key_dim * value_dim);
        std::vector<float> actual_state;
        std::vector<float> expected_output(heads * value_dim, 0.0f);
        std::vector<float> actual_output(heads * value_dim, 0.0f);
        for (float& x : q) x = activation(rng);
        for (float& x : k) x = activation(rng);
        for (float& x : v) x = activation(rng);
        for (float& x : expected_state) x = activation(rng);
        for (float& x : log_decay) x = decay_dist(rng);
        for (float& x : beta) x = beta_dist(rng);
        actual_state = expected_state;

        // Independent two-pass reference: decay the full state first, then
        // predict, apply the delta update, and read the updated state.
        for (std::size_t head = 0; head < heads; ++head) {
            const float decay = std::exp(log_decay[head]);
            float* state = expected_state.data() + head * key_dim * value_dim;
            for (std::size_t i = 0; i < key_dim * value_dim; ++i)
                state[i] *= decay;
            float prediction[8] = {};
            for (std::size_t i = 0; i < key_dim; ++i)
                for (std::size_t j = 0; j < value_dim; ++j)
                    prediction[j] += state[i * value_dim + j] * k[head * key_dim + i];
            for (std::size_t j = 0; j < value_dim; ++j)
                prediction[j] = beta[head] * (v[head * value_dim + j] - prediction[j]);
            for (std::size_t i = 0; i < key_dim; ++i) {
                for (std::size_t j = 0; j < value_dim; ++j) {
                    float& value = state[i * value_dim + j];
                    value += k[head * key_dim + i] * prediction[j];
                    expected_output[head * value_dim + j] +=
                        value * q[head * key_dim + i];
                }
            }
        }
        require(gated_delta_net_step_f32(
                    q.data(), k.data(), v.data(), log_decay.data(), beta.data(),
                    actual_state.data(), actual_output.data(),
                    heads, key_dim, value_dim, 1.0f),
                "fused Gated DeltaNet accepts randomized multi-head input");
        for (std::size_t i = 0; i < actual_state.size(); ++i)
            require(close(actual_state[i], expected_state[i], 2e-5f),
                    "fused Gated DeltaNet state matches two-pass reference");
        for (std::size_t i = 0; i < actual_output.size(); ++i)
            require(close(actual_output[i], expected_output[i], 2e-5f),
                    "fused Gated DeltaNet output matches two-pass reference");
    }
    require(!rms_norm_f32(nullptr, nullptr, nullptr, 0, 1e-6f),
            "RMSNorm rejects null/zero width");
    {
        const float x[] = {1.0f}, w[] = {1.0f};
        float y[] = {0.0f};
        require(!rms_norm_f32(x, w, y, 1, 0.0f), "RMSNorm rejects zero epsilon");
        require(!swiglu_f32(x, w, y, 0), "SwiGLU rejects zero width");
    }

    std::cout << "qwen35_scalar_ops=PASS rms_norm=PASS swiglu=PASS causal_conv=PASS gated_delta_net=PASS\n";
    return 0;
}
