#include "qwen35_ops.h"

#include <cmath>
#include <cstdint>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define RONIN_QWEN35_OPS_X86 1
#endif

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
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(width >= 32768)
#endif
    for (std::int64_t index = 0; index < static_cast<std::int64_t>(width); ++index) {
        const std::size_t i = static_cast<std::size_t>(index);
        const float x = gate[i];
        // Numerically stable SiLU(x) = x * sigmoid(x).
        const float silu = x >= 0.0f
            ? x / (1.0f + std::exp(-x))
            : x * std::exp(x) / (1.0f + std::exp(x));
        output[i] = silu * up[i];
    }
    return true;
}



bool causal_depthwise_conv1d_step_f32(
    const float* input, const float* weights, float* history, float* output,
    std::size_t channels, std::size_t kernel_size) noexcept {
    if (!input || !weights || !output || channels == 0 || kernel_size == 0 ||
        (kernel_size > 1 && !history)) return false;

    const std::size_t history_width = kernel_size - 1;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(channels >= 32768)
#endif
    for (std::int64_t channel_index = 0;
         channel_index < static_cast<std::int64_t>(channels); ++channel_index) {
        const std::size_t channel = static_cast<std::size_t>(channel_index);
        const float* w = weights + channel * kernel_size;
        float* h = history_width ? history + channel * history_width : nullptr;
        float sum = 0.0f;
        for (std::size_t tap = 0; tap < kernel_size; ++tap) {
            const float sample = tap < history_width ? h[tap] : input[channel];
            sum += w[tap] * sample;
        }
        output[channel] = sum >= 0.0f
            ? sum / (1.0f + std::exp(-sum))
            : sum * std::exp(sum) / (1.0f + std::exp(sum));

        // Keep the most recent kernel_size-1 raw inputs for the next token.
        for (std::size_t tap = 0; tap + 1 < history_width; ++tap)
            h[tap] = h[tap + 1];
        if (history_width) h[history_width - 1] = input[channel];
    }
    return true;
}

#if defined(RONIN_QWEN35_OPS_X86)
__attribute__((target("avx512f,fma")))
void gated_delta_net_head_avx512(
    const float* q, const float* k, const float* v,
    float decay, float beta, float* state, float* output,
    std::size_t key_dim, std::size_t value_dim,
    float query_scale) noexcept {
    alignas(64) float prediction[256] = {};
    __m512 decay_v = _mm512_set1_ps(decay);
    for (std::size_t i = 0; i < key_dim; ++i) {
        const __m512 key_v = _mm512_set1_ps(k[i]);
        const float* row = state + i * value_dim;
        for (std::size_t j = 0; j < value_dim; j += 16) {
            const __m512 old = _mm512_loadu_ps(row + j);
            const __m512 decayed = _mm512_mul_ps(old, decay_v);
            const __m512 prior = _mm512_load_ps(prediction + j);
            _mm512_store_ps(prediction + j,
                            _mm512_fmadd_ps(decayed, key_v, prior));
        }
    }

    const __m512 beta_v = _mm512_set1_ps(beta);
    for (std::size_t j = 0; j < value_dim; j += 16) {
        const __m512 predicted = _mm512_load_ps(prediction + j);
        const __m512 actual = _mm512_loadu_ps(v + j);
        _mm512_store_ps(prediction + j,
                        _mm512_mul_ps(beta_v, _mm512_sub_ps(actual, predicted)));
    }

    __m512 result[16];
    for (std::size_t j = 0; j < value_dim / 16; ++j)
        result[j] = _mm512_setzero_ps();
    for (std::size_t i = 0; i < key_dim; ++i) {
        const __m512 key_v = _mm512_set1_ps(k[i]);
        const __m512 query_v = _mm512_set1_ps(q[i]);
        float* row = state + i * value_dim;
        for (std::size_t j = 0; j < value_dim; j += 16) {
            const __m512 old = _mm512_loadu_ps(row + j);
            const __m512 decayed = _mm512_mul_ps(old, decay_v);
            const __m512 delta = _mm512_load_ps(prediction + j);
            const __m512 updated = _mm512_fmadd_ps(key_v, delta, decayed);
            _mm512_storeu_ps(row + j, updated);
            result[j / 16] = _mm512_fmadd_ps(updated, query_v, result[j / 16]);
        }
    }
    const __m512 scale_v = _mm512_set1_ps(query_scale);
    for (std::size_t j = 0; j < value_dim; j += 16)
        _mm512_storeu_ps(output + j,
                         _mm512_mul_ps(result[j / 16], scale_v));
}
#endif

bool gated_delta_net_step_f32(
    const float* query, const float* key, const float* value,
    const float* gate_log_decay, const float* beta,
    float* state, float* output,
    std::size_t value_heads, std::size_t key_dim, std::size_t value_dim,
    float query_scale) noexcept {
    if (!query || !key || !value || !gate_log_decay || !beta ||
        !state || !output || value_heads == 0 || key_dim == 0 ||
        value_dim == 0 || value_dim > 256 ||
        !std::isfinite(query_scale) || query_scale <= 0.0f)
        return false;

    for (std::size_t head = 0; head < value_heads; ++head) {
        if (!std::isfinite(gate_log_decay[head]) ||
            gate_log_decay[head] > 0.0f ||
            !std::isfinite(beta[head]) ||
            beta[head] < 0.0f || beta[head] > 1.0f)
            return false;
    }

    bool use_avx512 = false;
#if defined(RONIN_QWEN35_OPS_X86)
    __builtin_cpu_init();
    use_avx512 = __builtin_cpu_supports("avx512f") &&
                 __builtin_cpu_supports("fma") && value_dim % 16 == 0;
#endif
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t head_index = 0;
         head_index < static_cast<std::int64_t>(value_heads); ++head_index) {
        const std::size_t head = static_cast<std::size_t>(head_index);
        const float decay = std::exp(gate_log_decay[head]);
        const float* q = query + head * key_dim;
        const float* k = key + head * key_dim;
        const float* v = value + head * value_dim;
        float* s = state + head * key_dim * value_dim;
        float* out = output + head * value_dim;
#if defined(RONIN_QWEN35_OPS_X86)
        if (use_avx512) {
            gated_delta_net_head_avx512(
                q, k, v, decay, beta[head], s, out,
                key_dim, value_dim, query_scale);
            continue;
        }
#endif

        // Fixed-size per-head scratch keeps this hot path allocation-free.
        // The Qwen3.5-4B contract uses value_dim=128.
        float prediction[256] = {};
        float result[256] = {};

        // Compute prediction from the decayed state without writing a
        // separate decay pass. This removes one complete read+write sweep
        // over the 128x128 recurrent matrix for every head and token.
        for (std::size_t i = 0; i < key_dim; ++i) {
            const float* row = s + i * value_dim;
            const float key_value = k[i];
#if defined(_OPENMP)
#pragma omp simd
#endif
            for (std::size_t j = 0; j < value_dim; ++j)
                prediction[j] += (row[j] * decay) * key_value;
        }

        // Reuse prediction as delta after the reduction.
#if defined(_OPENMP)
#pragma omp simd
#endif
        for (std::size_t j = 0; j < value_dim; ++j)
            prediction[j] = beta[head] * (v[j] - prediction[j]);

        // Fuse state decay and delta update into one streaming pass:
        // S <- exp(g) S + k delta^T; output = S^T q.
        for (std::size_t i = 0; i < key_dim; ++i) {
            float* row = s + i * value_dim;
            const float key_value = k[i];
            const float query_value = q[i];
#if defined(_OPENMP)
#pragma omp simd
#endif
            for (std::size_t j = 0; j < value_dim; ++j) {
                const float decayed = row[j] * decay;
                row[j] = decayed + key_value * prediction[j];
                result[j] += row[j] * query_value;
            }
        }
#if defined(_OPENMP)
#pragma omp simd
#endif
        for (std::size_t j = 0; j < value_dim; ++j)
            out[j] = result[j] * query_scale;
    }
    return true;
}

} // namespace ronin::qwen35
