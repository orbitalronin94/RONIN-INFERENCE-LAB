#include "qwen35_linear.h"

#include "qwen35_q4k_projection.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define RONIN_QWEN35_LINEAR_X86 1
#endif

namespace ronin::qwen35 {
namespace {

struct BlockQ8_0 {
    std::uint16_t d;
    std::int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "GGML Q8_0 block layout mismatch");

#if defined(RONIN_QWEN35_LINEAR_X86)
__attribute__((target("avx2")))
std::int32_t dot_q8_0_block_avx2(const BlockQ8_0& a,
                                const BlockQ8_0& b) noexcept {
    __m256i accumulator = _mm256_setzero_si256();
    for (int half = 0; half < 2; ++half) {
        const __m128i av = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(a.qs + half * 16));
        const __m128i bv = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(b.qs + half * 16));
        const __m256i a16 = _mm256_cvtepi8_epi16(av);
        const __m256i b16 = _mm256_cvtepi8_epi16(bv);
        accumulator = _mm256_add_epi32(
            accumulator, _mm256_madd_epi16(a16, b16));
    }
    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), accumulator);
    std::int32_t sum = 0;
    for (const std::int32_t lane : lanes) sum += lane;
    return sum;
}
#endif

std::uint16_t fp32_to_fp16(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exponent = (bits >> 23) & 0xffu;
    const std::uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu)
        return static_cast<std::uint16_t>(sign | 0x7c00u |
            (mantissa ? 0x0200u : 0u));
    const int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (half_exponent <= 0) {
        if (half_exponent < -10) return static_cast<std::uint16_t>(sign);
        std::uint32_t significand = mantissa | 0x800000u;
        const int shift = 14 - half_exponent;
        std::uint32_t rounded = significand >> shift;
        const std::uint32_t remainder = significand & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (rounded & 1u)))
            ++rounded;
        return static_cast<std::uint16_t>(sign | rounded);
    }
    std::uint32_t rounded_mantissa = mantissa >> 13;
    const std::uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u ||
        (remainder == 0x1000u && (rounded_mantissa & 1u))) {
        ++rounded_mantissa;
        if (rounded_mantissa == 0x400u) {
            rounded_mantissa = 0;
            if (half_exponent + 1 >= 31)
                return static_cast<std::uint16_t>(sign | 0x7c00u);
            return static_cast<std::uint16_t>(sign |
                (static_cast<std::uint32_t>(half_exponent + 1) << 10));
        }
    }
    return static_cast<std::uint16_t>(sign |
        (static_cast<std::uint32_t>(half_exponent) << 10) | rounded_mantissa);
}

float fp16_to_fp32(std::uint16_t h) noexcept {
    const int sign = (h >> 15) & 1;
    const int exponent = (h >> 10) & 0x1f;
    const int mantissa = h & 0x3ff;
    const float polarity = sign ? -1.0f : 1.0f;
    if (exponent == 0)
        return polarity * std::ldexp(static_cast<float>(mantissa), -24);
    if (exponent == 31)
        return mantissa ? std::numeric_limits<float>::quiet_NaN()
                        : polarity * std::numeric_limits<float>::infinity();
    return polarity * std::ldexp(1.0f + static_cast<float>(mantissa) / 1024.0f,
                                 exponent - 15);
}

bool q8_0_gemv(const gguf::TensorView& weights, const float* input,
               float* output, bool force_scalar, std::string* error) {
    auto fail = [&](const char* message) {
        if (error) *error = message;
        return false;
    };
    if (!input || !output || !weights.data) return fail("null Q8_0 GEMV argument");
    if (weights.dimensions.size() != 2) return fail("Q8_0 GEMV requires a 2-D [K,N] tensor");
    const std::uint64_t k64 = weights.dimensions[0];
    const std::uint64_t rows64 = weights.dimensions[1];
    if (k64 == 0 || rows64 == 0 || k64 % 32 != 0)
        return fail("Q8_0 GEMV K must be nonzero and divisible by 32");
    if (k64 > std::numeric_limits<std::size_t>::max() ||
        rows64 > std::numeric_limits<std::size_t>::max())
        return fail("Q8_0 GEMV dimensions exceed addressable size");
    const std::size_t k = static_cast<std::size_t>(k64);
    const std::size_t rows = static_cast<std::size_t>(rows64);
    const std::size_t blocks_per_row = k / 32;
    if (rows > std::numeric_limits<std::size_t>::max() / blocks_per_row)
        return fail("Q8_0 GEMV block count overflows");
    const std::size_t block_count = rows * blocks_per_row;
    if (block_count > std::numeric_limits<std::size_t>::max() / sizeof(BlockQ8_0) ||
        weights.bytes != block_count * sizeof(BlockQ8_0))
        return fail("Q8_0 GEMV payload size does not match tensor dimensions");

    const auto* row_weights = reinterpret_cast<const BlockQ8_0*>(weights.data);
    std::vector<BlockQ8_0> quantized_input(blocks_per_row);
    for (std::size_t block = 0; block < blocks_per_row; ++block) {
        BlockQ8_0& q = quantized_input[block];
        const float* source = input + block * 32;
        float amax = 0.0f;
        for (std::size_t i = 0; i < 32; ++i)
            amax = std::max(amax, std::fabs(source[i]));
        const float d = amax / 127.0f;
        q.d = fp32_to_fp16(d);
        const float inverse = d > 0.0f ? 1.0f / d : 0.0f;
        for (std::size_t i = 0; i < 32; ++i) {
            const float scaled = source[i] * inverse;
            const long rounded = std::lround(scaled);
            q.qs[i] = static_cast<std::int8_t>(
                std::max(-127L, std::min(127L, rounded)));
        }
    }

    bool use_avx2 = false;
#if defined(RONIN_QWEN35_LINEAR_X86)
    __builtin_cpu_init();
    use_avx2 = !force_scalar && __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma");
#else
    (void)force_scalar;
#endif
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t row_index = 0;
         row_index < static_cast<std::int64_t>(rows); ++row_index) {
        const std::size_t row = static_cast<std::size_t>(row_index);
        const BlockQ8_0* weight_blocks = row_weights + row * blocks_per_row;
        float sum = 0.0f;
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            const BlockQ8_0& w = weight_blocks[block];
            const BlockQ8_0& x = quantized_input[block];
            std::int32_t dot = 0;
#if defined(RONIN_QWEN35_LINEAR_X86)
            if (use_avx2) {
                dot = dot_q8_0_block_avx2(w, x);
            } else
#endif
            {
                for (std::size_t i = 0; i < 32; ++i)
                    dot += static_cast<std::int32_t>(w.qs[i]) *
                           static_cast<std::int32_t>(x.qs[i]);
            }
            const float scale = fp16_to_fp32(w.d) * fp16_to_fp32(x.d);
            sum += scale * static_cast<float>(dot);
        }
        output[row] = sum;
    }
    if (error) error->clear();
    return true;
}

bool f32_gemv(const gguf::TensorView& weights, const float* input,
              float* output, bool force_scalar, std::string* error) {
    auto fail = [&](const char* message) {
        if (error) *error = message;
        return false;
    };
    if (!input || !output || !weights.data) return fail("null F32 GEMV argument");
    if (weights.dimensions.size() != 2) return fail("F32 GEMV requires a 2-D [K,N] tensor");
    const std::uint64_t k64 = weights.dimensions[0];
    const std::uint64_t rows64 = weights.dimensions[1];
    if (k64 == 0 || rows64 == 0 ||
        k64 > std::numeric_limits<std::size_t>::max() ||
        rows64 > std::numeric_limits<std::size_t>::max())
        return fail("F32 GEMV dimensions are invalid or exceed addressable size");
    const std::size_t k = static_cast<std::size_t>(k64);
    const std::size_t rows = static_cast<std::size_t>(rows64);
    if (rows > std::numeric_limits<std::size_t>::max() / k ||
        weights.bytes != rows * k * sizeof(float))
        return fail("F32 GEMV payload size does not match tensor dimensions");

    const auto* row_weights = reinterpret_cast<const float*>(weights.data);
    bool use_avx2 = false;
#if defined(RONIN_QWEN35_LINEAR_X86)
    __builtin_cpu_init();
    use_avx2 = !force_scalar && __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma");
#else
    (void)force_scalar;
#endif
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t row_index = 0;
         row_index < static_cast<std::int64_t>(rows); ++row_index) {
        const std::size_t row = static_cast<std::size_t>(row_index);
        const float* w = row_weights + row * k;
#if defined(RONIN_QWEN35_LINEAR_X86)
        if (use_avx2) {
            __m256 accumulator = _mm256_setzero_ps();
            std::size_t i = 0;
            for (; i + 8 <= k; i += 8) {
                const __m256 a = _mm256_loadu_ps(w + i);
                const __m256 b = _mm256_loadu_ps(input + i);
                accumulator = _mm256_fmadd_ps(a, b, accumulator);
            }
            alignas(32) float lanes[8];
            _mm256_store_ps(lanes, accumulator);
            float sum = 0.0f;
            for (float lane : lanes) sum += lane;
            for (; i < k; ++i) sum += w[i] * input[i];
            output[row] = sum;
            continue;
        }
#endif
        float sum = 0.0f;
        for (std::size_t i = 0; i < k; ++i) sum += w[i] * input[i];
        output[row] = sum;
    }
    if (error) error->clear();
    return true;
}

} // namespace

bool linear_f32(const gguf::TensorView& weights, const float* input,
                float* output, bool force_scalar, std::string* error) {
    switch (weights.ggml_type) {
        case 12:
            return q4k_gemv_f32(weights, input, output, force_scalar, error);
        case 8:
            return q8_0_gemv(weights, input, output, force_scalar, error);
        case 0:
            return f32_gemv(weights, input, output, force_scalar, error);
        default:
            if (error) *error = "unsupported Qwen3.5 linear tensor GGML type " +
                                std::to_string(weights.ggml_type);
            return false;
    }
}

} // namespace ronin::qwen35
