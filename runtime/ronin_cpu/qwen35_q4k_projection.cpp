#include "qwen35_q4k_projection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define RONIN_Q4K_HAS_TARGETS 1
#endif

namespace ronin::qwen35 {
namespace {

struct BlockQ4K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::array<std::uint8_t, 12> scales;
    std::array<std::uint8_t, 128> qs;
};
struct BlockQ8K {
    float d;
    std::array<std::int8_t, 256> qs;
    std::array<std::int16_t, 16> bsums;
};
static_assert(sizeof(BlockQ4K) == 144, "GGML Q4_K block layout mismatch");
static_assert(sizeof(BlockQ8K) == 292, "GGML Q8_K block layout mismatch");

float fp16_to_fp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
    std::uint32_t exponent = (h >> 10) & 0x1fu;
    std::uint32_t mantissa = h & 0x03ffu;
    std::uint32_t bits = sign;
    if (exponent == 0) {
        if (mantissa != 0) {
            int unbiased = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --unbiased;
            }
            mantissa &= 0x03ffu;
            bits |= static_cast<std::uint32_t>(unbiased + 127) << 23;
            bits |= mantissa << 13;
        }
    } else if (exponent == 31) {
        bits |= 0x7f800000u | (mantissa << 13);
    } else {
        bits |= (exponent - 15u + 127u) << 23;
        bits |= mantissa << 13;
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

void get_scale_min_k4(int j, const std::uint8_t* q,
                      std::uint8_t* d, std::uint8_t* m) noexcept {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void quantize_q8k(const float* input, std::size_t k,
                  std::vector<BlockQ8K>& blocks) {
    const std::size_t count = k / 256;
    blocks.resize(count);
    for (std::size_t block_index = 0; block_index < count; ++block_index) {
        BlockQ8K& block = blocks[block_index];
        const float* source = input + block_index * 256;
        float amax = 0.0f;
        for (std::size_t i = 0; i < 256; ++i)
            amax = std::max(amax, std::fabs(source[i]));
        block.d = amax / 127.0f;
        const float inverse = block.d > 0.0f ? 1.0f / block.d : 0.0f;
        block.bsums.fill(0);
        for (std::size_t i = 0; i < 256; ++i) {
            const long rounded = std::lround(source[i] * inverse);
            const long clipped = std::max(-127L, std::min(127L, rounded));
            block.qs[i] = static_cast<std::int8_t>(clipped);
            block.bsums[i / 16] = static_cast<std::int16_t>(
                block.bsums[i / 16] + block.qs[i]);
        }
    }
}

float dot_q4k_q8k_scalar(const BlockQ4K& x,
                         const BlockQ8K& y) noexcept {
    const float d = y.d * fp16_to_fp32(x.d);
    const float dmin = -y.d * fp16_to_fp32(x.dmin);
    std::int64_t sum_scaled = 0;
    std::int64_t sum_min = 0;
    for (int group = 0; group < 8; ++group) {
        std::uint8_t scale = 0, minimum = 0;
        get_scale_min_k4(group, x.scales.data(), &scale, &minimum);
        const int packed_group = (group / 2) * 32;
        const int activation_group = group * 32;
        std::int32_t dot = 0;
        for (int i = 0; i < 32; ++i) {
            const std::uint8_t packed = x.qs[packed_group + i];
            const int q4 = (group & 1) ? (packed >> 4) : (packed & 0x0f);
            dot += q4 * static_cast<int>(y.qs[activation_group + i]);
        }
        const int q8_sum = static_cast<int>(y.bsums[group * 2]) +
                           static_cast<int>(y.bsums[group * 2 + 1]);
        sum_scaled += static_cast<std::int64_t>(scale) * dot;
        sum_min += static_cast<std::int64_t>(minimum) * q8_sum;
    }
    return d * static_cast<float>(sum_scaled) +
           dmin * static_cast<float>(sum_min);
}

#if defined(RONIN_Q4K_HAS_TARGETS)
__attribute__((target("avx2,fma")))
float dot_q4k_q8k_avx2_row(const BlockQ4K* weights,
                           const BlockQ8K* activations,
                           int block_count) noexcept {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256 scaled_acc = _mm256_setzero_ps();
    float min_acc = 0.0f;
    for (int block = 0; block < block_count; ++block) {
        const BlockQ4K& x = weights[block];
        const BlockQ8K& y = activations[block];
        std::uint8_t scales[8]{};
        std::uint8_t mins[8]{};
        for (int group = 0; group < 8; ++group)
            get_scale_min_k4(group, x.scales.data(), &scales[group], &mins[group]);

        __m256i block_dot = _mm256_setzero_si256();
        std::int64_t block_min = 0;
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i packed = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(x.qs.data() + pair * 32));
            const __m256i q4_low = _mm256_and_si256(packed, nibble_mask);
            const __m256i q4_high = _mm256_and_si256(
                _mm256_srli_epi16(packed, 4), nibble_mask);
            const std::int8_t* q8 = y.qs.data() + pair * 64;
            const __m256i q8_low = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(q8));
            const __m256i q8_high = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(q8 + 32));
            __m256i dot_low = _mm256_maddubs_epi16(q4_low, q8_low);
            __m256i dot_high = _mm256_maddubs_epi16(q4_high, q8_high);
            dot_low = _mm256_madd_epi16(
                _mm256_set1_epi16(static_cast<std::int16_t>(scales[pair * 2])),
                dot_low);
            dot_high = _mm256_madd_epi16(
                _mm256_set1_epi16(static_cast<std::int16_t>(scales[pair * 2 + 1])),
                dot_high);
            block_dot = _mm256_add_epi32(
                block_dot, _mm256_add_epi32(dot_low, dot_high));

            const int group0 = pair * 2;
            const int group1 = group0 + 1;
            const int q8_sum0 = static_cast<int>(y.bsums[group0 * 2]) +
                                static_cast<int>(y.bsums[group0 * 2 + 1]);
            const int q8_sum1 = static_cast<int>(y.bsums[group1 * 2]) +
                                static_cast<int>(y.bsums[group1 * 2 + 1]);
            block_min += static_cast<std::int64_t>(mins[group0]) * q8_sum0;
            block_min += static_cast<std::int64_t>(mins[group1]) * q8_sum1;
        }
        const float d = y.d * fp16_to_fp32(x.d);
        const float dmin = -y.d * fp16_to_fp32(x.dmin);
        scaled_acc = _mm256_fmadd_ps(
            _mm256_set1_ps(d), _mm256_cvtepi32_ps(block_dot), scaled_acc);
        min_acc += dmin * static_cast<float>(block_min);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, scaled_acc);
    float result = min_acc;
    for (float lane : lanes) result += lane;
    return result;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
float dot_q4k_q8k_vnni_row(
    const BlockQ4K* weights, const BlockQ8K* activations, int block_count) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m512 scaled_acc = _mm512_setzero_ps();
    __m128 min_acc = _mm_setzero_ps();
    static constexpr std::uint32_t kmask1 = 0x3f3f3f3f;
    static constexpr std::uint32_t kmask2 = 0x0f0f0f0f;
    static constexpr std::uint32_t kmask3 = 0x03030303;

    for (int block = 0; block < block_count; ++block) {
        const BlockQ4K& x = weights[block];
        const BlockQ8K& y = activations[block];
        std::uint32_t unpacked[4];
        std::memcpy(unpacked, x.scales.data(), 12);
        unpacked[3] = ((unpacked[2] >> 4) & kmask2) |
                      (((unpacked[1] >> 6) & kmask3) << 4);
        const std::uint32_t upper = unpacked[1] & kmask1;
        unpacked[1] = (unpacked[2] & kmask2) |
                      (((unpacked[0] >> 6) & kmask3) << 4);
        unpacked[2] = upper;
        unpacked[0] &= kmask1;

        const __m256i scales_and_mins = _mm256_cvtepu8_epi16(
            _mm_set_epi32(unpacked[3], unpacked[2], unpacked[1], unpacked[0]));
        const std::uint8_t* scales =
            reinterpret_cast<const std::uint8_t*>(&unpacked[0]);

        const __m256i q8_sums_256 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(y.bsums.data()));
        const __m128i q8_sums = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8_sums_256, 0),
            _mm256_extracti128_si256(q8_sums_256, 1));
        const __m128i min_products = _mm_madd_epi16(
            _mm256_extracti128_si256(scales_and_mins, 1), q8_sums);

        const float d = y.d * fp16_to_fp32(x.d);
        const float dmin = -y.d * fp16_to_fp32(x.dmin);
        min_acc = _mm_fmadd_ps(
            _mm_set1_ps(dmin), _mm_cvtepi32_ps(min_products), min_acc);

        __m512i block_dot = _mm512_setzero_si512();
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i packed = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(x.qs.data() + pair * 32));
            const __m256i q4_low = _mm256_and_si256(packed, nibble_mask);
            const __m256i q4_high = _mm256_and_si256(
                _mm256_srli_epi16(packed, 4), nibble_mask);
            __m512i q4_values = _mm512_castsi256_si512(q4_low);
            q4_values = _mm512_inserti64x4(q4_values, q4_high, 1);
            const __m512i q8_values = _mm512_loadu_si512(
                reinterpret_cast<const void*>(y.qs.data() + pair * 64));

            __m512i lane_scales = _mm512_set1_epi32(
                static_cast<int>(scales[pair * 2 + 1]));
            lane_scales = _mm512_mask_mov_epi32(
                lane_scales, 0x00ff,
                _mm512_set1_epi32(static_cast<int>(scales[pair * 2])));
            const __m512i dot = _mm512_dpbusd_epi32(
                _mm512_setzero_si512(), q4_values, q8_values);
            block_dot = _mm512_add_epi32(
                block_dot, _mm512_mullo_epi32(dot, lane_scales));
        }
        scaled_acc = _mm512_fmadd_ps(
            _mm512_set1_ps(d), _mm512_cvtepi32_ps(block_dot), scaled_acc);
    }

    alignas(64) float scaled_lanes[16];
    alignas(16) float min_lanes[4];
    _mm512_store_ps(scaled_lanes, scaled_acc);
    _mm_store_ps(min_lanes, min_acc);
    float result = 0.0f;
    for (float lane : scaled_lanes) result += lane;
    for (float lane : min_lanes) result += lane;
    return result;
}

__attribute__((target("avx2")))
void dot_q4k_q8k_avx2_4row(const BlockQ4K* const* weights,
                           const BlockQ8K* activations, int block_count,
                           float* const* outputs) noexcept {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    float results[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int block = 0; block < block_count; ++block) {
        const BlockQ8K& activation = activations[block];
        __m256i accum[4] = {
            _mm256_setzero_si256(), _mm256_setzero_si256(),
            _mm256_setzero_si256(), _mm256_setzero_si256()
        };
        std::int64_t sum_min[4] = {0, 0, 0, 0};

        for (int pair = 0; pair < 4; ++pair) {
            const std::int8_t* q8 = activation.qs.data() + pair * 64;
            const __m256i q8_low = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(q8));
            const __m256i q8_high = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(q8 + 32));
            const int group0 = pair * 2;
            const int group1 = group0 + 1;
            const int q8_sum0 = static_cast<int>(activation.bsums[group0 * 2]) +
                                static_cast<int>(activation.bsums[group0 * 2 + 1]);
            const int q8_sum1 = static_cast<int>(activation.bsums[group1 * 2]) +
                                static_cast<int>(activation.bsums[group1 * 2 + 1]);

            for (int row = 0; row < 4; ++row) {
                const BlockQ4K& weight = weights[row][block];
                std::uint8_t scale0 = 0, min0 = 0, scale1 = 0, min1 = 0;
                get_scale_min_k4(group0, weight.scales.data(), &scale0, &min0);
                get_scale_min_k4(group1, weight.scales.data(), &scale1, &min1);
                const __m256i packed = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(weight.qs.data() + pair * 32));
                const __m256i q4_low = _mm256_and_si256(packed, nibble_mask);
                const __m256i q4_high = _mm256_and_si256(
                    _mm256_srli_epi16(packed, 4), nibble_mask);
                __m256i dot_low = _mm256_maddubs_epi16(q4_low, q8_low);
                __m256i dot_high = _mm256_maddubs_epi16(q4_high, q8_high);
                dot_low = _mm256_madd_epi16(
                    _mm256_set1_epi16(static_cast<std::int16_t>(scale0)), dot_low);
                dot_high = _mm256_madd_epi16(
                    _mm256_set1_epi16(static_cast<std::int16_t>(scale1)), dot_high);
                accum[row] = _mm256_add_epi32(
                    accum[row], _mm256_add_epi32(dot_low, dot_high));
                sum_min[row] += static_cast<std::int64_t>(min0) * q8_sum0;
                sum_min[row] += static_cast<std::int64_t>(min1) * q8_sum1;
            }
        }

        for (int row = 0; row < 4; ++row) {
            alignas(32) std::int32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), accum[row]);
            std::int64_t sum_scaled = 0;
            for (int lane = 0; lane < 8; ++lane) sum_scaled += lanes[lane];
            const float d = activation.d * fp16_to_fp32(weights[row][block].d);
            const float dmin = -activation.d * fp16_to_fp32(weights[row][block].dmin);
            results[row] += d * static_cast<float>(sum_scaled) +
                            dmin * static_cast<float>(sum_min[row]);
        }
    }
    for (int row = 0; row < 4; ++row) *outputs[row] = results[row];
}
#endif

} // namespace

bool q4k_dequantize_row_f32(const gguf::TensorView& weights, std::size_t row,
                           float* output, std::string* error) {
    auto fail = [&](const char* message) {
        if (error) *error = message;
        return false;
    };
    if (!output || !weights.data) return fail("null Q4_K row dequantization argument");
    if (weights.ggml_type != 12 || weights.dimensions.size() != 2)
        return fail("Q4_K row dequantization requires a 2-D GGML_TYPE_Q4_K tensor");
    const std::uint64_t k64 = weights.dimensions[0];
    const std::uint64_t rows64 = weights.dimensions[1];
    if (k64 == 0 || k64 % 256 != 0 ||
        k64 > std::numeric_limits<std::size_t>::max() ||
        rows64 > std::numeric_limits<std::size_t>::max())
        return fail("Q4_K row dequantization dimensions are invalid");
    const std::size_t k = static_cast<std::size_t>(k64);
    const std::size_t rows = static_cast<std::size_t>(rows64);
    if (row >= rows) return fail("Q4_K row index is out of range");
    const std::size_t blocks_per_row = k / 256;
    if (rows > std::numeric_limits<std::size_t>::max() / blocks_per_row ||
        rows * blocks_per_row > std::numeric_limits<std::size_t>::max() / sizeof(BlockQ4K) ||
        weights.bytes != rows * blocks_per_row * sizeof(BlockQ4K))
        return fail("Q4_K row payload size does not match tensor dimensions");

    const auto* all_rows = reinterpret_cast<const BlockQ4K*>(weights.data);
    const BlockQ4K* blocks = all_rows + row * blocks_per_row;
    for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
        const BlockQ4K& block = blocks[block_index];
        const float d = fp16_to_fp32(block.d);
        const float dmin = fp16_to_fp32(block.dmin);
        for (int group = 0; group < 8; ++group) {
            std::uint8_t scale = 0, minimum = 0;
            get_scale_min_k4(group, block.scales.data(), &scale, &minimum);
            const std::size_t packed_offset = static_cast<std::size_t>(group / 2) * 32;
            const std::size_t output_offset = block_index * 256 +
                                              static_cast<std::size_t>(group) * 32;
            for (std::size_t i = 0; i < 32; ++i) {
                const std::uint8_t packed = block.qs[packed_offset + i];
                const std::uint8_t q4 = (group & 1) ? (packed >> 4) : (packed & 0x0f);
                output[output_offset + i] =
                    d * static_cast<float>(scale) * static_cast<float>(q4) -
                    dmin * static_cast<float>(minimum);
            }
        }
    }
    if (error) error->clear();
    return true;
}

bool q4k_gemv_f32(const gguf::TensorView& weights, const float* input,
                  float* output, bool force_scalar, std::string* error) {
    auto fail = [&](const char* message) {
        if (error) *error = message;
        return false;
    };
    if (!input || !output || !weights.data) return fail("null Q4_K GEMV argument");
    if (weights.ggml_type != 12) return fail("Q4_K GEMV requires GGML_TYPE_Q4_K");
    if (weights.dimensions.size() != 2) return fail("Q4_K GEMV requires a 2-D [K,N] tensor");
    const std::uint64_t k64 = weights.dimensions[0];
    const std::uint64_t rows64 = weights.dimensions[1];
    if (k64 == 0 || rows64 == 0 || k64 % 256 != 0)
        return fail("Q4_K GEMV dimensions must have nonzero K divisible by 256");
    if (k64 > std::numeric_limits<std::size_t>::max() ||
        rows64 > std::numeric_limits<std::size_t>::max())
        return fail("Q4_K GEMV dimensions exceed addressable size");
    const std::size_t k = static_cast<std::size_t>(k64);
    const std::size_t rows = static_cast<std::size_t>(rows64);
    const std::size_t blocks_per_row = k / 256;
    if (rows > std::numeric_limits<std::size_t>::max() / blocks_per_row)
        return fail("Q4_K GEMV block count overflows");
    const std::size_t block_count = rows * blocks_per_row;
    if (block_count > std::numeric_limits<std::size_t>::max() / sizeof(BlockQ4K) ||
        weights.bytes != block_count * sizeof(BlockQ4K))
        return fail("Q4_K GEMV payload size does not match tensor dimensions");

    std::vector<BlockQ8K> activations;
    quantize_q8k(input, k, activations);
    const auto* row_weights = reinterpret_cast<const BlockQ4K*>(weights.data);
    // Benchmark-only override: auto, vnni, avx2, avx2_4row, or scalar.
    const char* requested_kernel = std::getenv("RONIN_Q4K_KERNEL");
    const bool request_auto = !requested_kernel ||
                              std::strcmp(requested_kernel, "auto") == 0;
    const bool request_vnni = request_auto ||
                              std::strcmp(requested_kernel, "vnni") == 0;
    const bool request_avx2 = request_auto ||
                              std::strcmp(requested_kernel, "avx2") == 0 ||
                              std::strcmp(requested_kernel, "avx2_4row") == 0;
    const bool request_avx2_4row = requested_kernel &&
                                   std::strcmp(requested_kernel, "avx2_4row") == 0;
    const bool request_avx2_row = requested_kernel &&
                                  std::strcmp(requested_kernel, "avx2") == 0;
    bool use_avx2 = false;
    bool use_vnni = false;
#if defined(RONIN_Q4K_HAS_TARGETS)
    __builtin_cpu_init();
    use_avx2 = !force_scalar && request_avx2 &&
               __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    use_vnni = !force_scalar && request_vnni &&
               __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512vnni");
#endif
    const std::size_t row_groups = (rows + 3) / 4;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t group_index = 0;
         group_index < static_cast<std::int64_t>(row_groups); ++group_index) {
        const std::size_t first_row = static_cast<std::size_t>(group_index) * 4;
#if defined(RONIN_Q4K_HAS_TARGETS)
        if (use_avx2 && first_row + 3 < rows &&
            (request_avx2_4row || (!use_vnni && !request_avx2_row))) {
            const BlockQ4K* row_weights_4[] = {
                row_weights + (first_row + 0) * blocks_per_row,
                row_weights + (first_row + 1) * blocks_per_row,
                row_weights + (first_row + 2) * blocks_per_row,
                row_weights + (first_row + 3) * blocks_per_row
            };
            float* row_outputs_4[] = {
                output + first_row + 0, output + first_row + 1,
                output + first_row + 2, output + first_row + 3
            };
            dot_q4k_q8k_avx2_4row(row_weights_4, activations.data(),
                                      static_cast<int>(blocks_per_row), row_outputs_4);
            continue;
        }
#endif
        const std::size_t end_row = std::min(rows, first_row + 4);
        for (std::size_t row = first_row; row < end_row; ++row) {
            const BlockQ4K* weights_for_row = row_weights + row * blocks_per_row;
#if defined(RONIN_Q4K_HAS_TARGETS)
            if (use_vnni) {
                output[row] = dot_q4k_q8k_vnni_row(
                    weights_for_row, activations.data(),
                    static_cast<int>(blocks_per_row));
                continue;
            }
            if (use_avx2) {
                output[row] = dot_q4k_q8k_avx2_row(
                    weights_for_row, activations.data(),
                    static_cast<int>(blocks_per_row));
                continue;
            }
#endif
            float sum = 0.0f;
            for (std::size_t block = 0; block < blocks_per_row; ++block)
                sum += dot_q4k_q8k_scalar(weights_for_row[block], activations[block]);
            output[row] = sum;
        }
    }
    if (error) error->clear();
    return true;
}


bool q4k_gemv_multi_f32(const gguf::TensorView* const* weights,
                        float* const* outputs, std::size_t matrix_count,
                        const float* input, bool force_scalar,
                        std::string* error) {
    auto fail = [&](const char* message) {
        if (error) *error = message;
        return false;
    };
    if (!weights || !outputs || !input || matrix_count == 0)
        return fail("null/empty batched Q4_K GEMV argument");

    struct MatrixRange {
        const BlockQ4K* weights = nullptr;
        float* output = nullptr;
        std::size_t first_row = 0;
        std::size_t rows = 0;
    };
    std::vector<MatrixRange> ranges(matrix_count);
    std::size_t k = 0;
    std::size_t total_rows = 0;
    std::size_t blocks_per_row = 0;
    for (std::size_t matrix = 0; matrix < matrix_count; ++matrix) {
        const gguf::TensorView* tensor = weights[matrix];
        if (!tensor || !outputs[matrix] || !tensor->data ||
            tensor->ggml_type != 12 || tensor->dimensions.size() != 2)
            return fail("batched Q4_K GEMV requires non-null Q4_K matrices and outputs");
        const std::uint64_t k64 = tensor->dimensions[0];
        const std::uint64_t rows64 = tensor->dimensions[1];
        if (k64 == 0 || rows64 == 0 || k64 % 256 != 0 ||
            k64 > std::numeric_limits<std::size_t>::max() ||
            rows64 > std::numeric_limits<std::size_t>::max())
            return fail("batched Q4_K GEMV dimensions are invalid");
        const std::size_t matrix_k = static_cast<std::size_t>(k64);
        const std::size_t matrix_rows = static_cast<std::size_t>(rows64);
        if (matrix == 0) {
            k = matrix_k;
            blocks_per_row = k / 256;
        } else if (matrix_k != k) {
            return fail("batched Q4_K GEMV matrices must share input width");
        }
        if (matrix_rows > std::numeric_limits<std::size_t>::max() / blocks_per_row ||
            matrix_rows * blocks_per_row > std::numeric_limits<std::size_t>::max() /
                                                sizeof(BlockQ4K) ||
            tensor->bytes != matrix_rows * blocks_per_row * sizeof(BlockQ4K))
            return fail("batched Q4_K GEMV payload size does not match dimensions");
        if (matrix_rows > std::numeric_limits<std::size_t>::max() - total_rows)
            return fail("batched Q4_K GEMV total row count overflows");
        ranges[matrix] = {
            reinterpret_cast<const BlockQ4K*>(tensor->data),
            outputs[matrix], total_rows, matrix_rows
        };
        total_rows += matrix_rows;
    }

    std::vector<BlockQ8K> activations;
    quantize_q8k(input, k, activations);
    const char* requested_kernel = std::getenv("RONIN_Q4K_KERNEL");
    const bool request_auto = !requested_kernel ||
                              std::strcmp(requested_kernel, "auto") == 0;
    const bool request_vnni = request_auto ||
                              std::strcmp(requested_kernel, "vnni") == 0;
    const bool request_avx2 = request_auto ||
                              std::strcmp(requested_kernel, "avx2") == 0 ||
                              std::strcmp(requested_kernel, "avx2_4row") == 0;
    const bool request_avx2_4row = requested_kernel &&
                                   std::strcmp(requested_kernel, "avx2_4row") == 0;
    bool use_avx2 = false;
    bool use_vnni = false;
#if defined(RONIN_Q4K_HAS_TARGETS)
    __builtin_cpu_init();
    use_avx2 = !force_scalar && request_avx2 &&
               __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    use_vnni = !force_scalar && request_vnni &&
               __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512vnni");
#else
    (void)force_scalar;
#endif

    const std::size_t row_groups = (total_rows + 3) / 4;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t group_index = 0;
         group_index < static_cast<std::int64_t>(row_groups); ++group_index) {
        const std::size_t first_row = static_cast<std::size_t>(group_index) * 4;
#if defined(RONIN_Q4K_HAS_TARGETS)
        if (use_avx2 && first_row + 3 < total_rows &&
            (request_avx2_4row || !use_vnni)) {
            const BlockQ4K* row_weights_4[4];
            float* row_outputs_4[4];
            for (std::size_t offset = 0; offset < 4; ++offset) {
                const std::size_t global_row = first_row + offset;
                std::size_t matrix = 0;
                while (matrix + 1 < matrix_count &&
                       global_row >= ranges[matrix].first_row + ranges[matrix].rows)
                    ++matrix;
                const MatrixRange& range = ranges[matrix];
                const std::size_t row = global_row - range.first_row;
                row_weights_4[offset] = range.weights + row * blocks_per_row;
                row_outputs_4[offset] = range.output + row;
            }
            dot_q4k_q8k_avx2_4row(row_weights_4, activations.data(),
                                  static_cast<int>(blocks_per_row), row_outputs_4);
            continue;
        }
#endif
        const std::size_t end_row = std::min(total_rows, first_row + 4);
        for (std::size_t global_row = first_row; global_row < end_row; ++global_row) {
            std::size_t matrix = 0;
            while (matrix + 1 < matrix_count &&
                   global_row >= ranges[matrix].first_row + ranges[matrix].rows)
                ++matrix;
            const MatrixRange& range = ranges[matrix];
            const std::size_t row = global_row - range.first_row;
            const BlockQ4K* row_weights = range.weights + row * blocks_per_row;
#if defined(RONIN_Q4K_HAS_TARGETS)
            if (use_vnni) {
                range.output[row] = dot_q4k_q8k_vnni_row(
                    row_weights, activations.data(), static_cast<int>(blocks_per_row));
                continue;
            }
            if (use_avx2) {
                range.output[row] = dot_q4k_q8k_avx2_row(
                    row_weights, activations.data(), static_cast<int>(blocks_per_row));
                continue;
            }
#endif
            float sum = 0.0f;
            for (std::size_t block = 0; block < blocks_per_row; ++block)
                sum += dot_q4k_q8k_scalar(row_weights[block], activations[block]);
            range.output[row] = sum;
        }
    }
    if (error) error->clear();
    return true;
}

} // namespace ronin::qwen35
