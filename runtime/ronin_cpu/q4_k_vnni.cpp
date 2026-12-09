// Experimental GGML-compatible Q4_K x Q8_K block dot product.
// Scalar reference plus runtime-dispatched AVX-512 VNNI. Kernel microbenchmark only.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define RONIN_X86_TARGETS 1
#endif

struct BlockQ4K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::array<std::uint8_t, 12> scales;
    std::array<std::uint8_t, 128> qs;
};

struct BlockQ4KPrepared {
    std::uint16_t d;
    std::uint16_t dmin;
    std::array<std::uint8_t, 16> scale_min;
    std::array<std::uint8_t, 128> qs;
};

struct BlockQ4KScaleCache {
    std::array<std::uint8_t, 16> scale_min;
};

static_assert(sizeof(BlockQ4KPrepared) == 148, "prepared Q4_K block size mismatch");
static_assert(sizeof(BlockQ4KScaleCache) == 16, "Q4_K scale cache size mismatch");

struct BlockQ8K {
    float d;
    std::array<std::int8_t, 256> qs;
    std::array<std::int16_t, 16> bsums;
};

static_assert(sizeof(BlockQ4K) == 144, "Q4_K block layout mismatch");
static_assert(sizeof(BlockQ8K) == 292, "Q8_K block layout mismatch");

static float fp16_to_fp32(std::uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exponent = (h >> 10) & 0x1f;
    const int mantissa = h & 0x3ff;
    const float polarity = sign ? -1.0f : 1.0f;
    if (exponent == 0) {
        return polarity * std::ldexp(static_cast<float>(mantissa), -24);
    }
    if (exponent == 31) {
        return mantissa ? NAN : polarity * INFINITY;
    }
    return polarity * std::ldexp(1.0f + static_cast<float>(mantissa) / 1024.0f,
                                 exponent - 15);
}

static const std::array<float, 65536> kFp16ToFp32Table = [] {
        std::array<float, 65536> values{};
        for (std::uint32_t i = 0; i < values.size(); ++i) {
            const std::uint32_t sign = (i & 0x8000u) << 16;
            std::uint32_t exponent = (i >> 10) & 0x1fu;
            std::uint32_t mantissa = i & 0x3ffu;
            std::uint32_t bits = sign;
            if (exponent == 0) {
                if (mantissa != 0) {
                    int unbiased = -14;
                    while ((mantissa & 0x400u) == 0) {
                        mantissa <<= 1;
                        --unbiased;
                    }
                    mantissa &= 0x3ffu;
                    bits |= static_cast<std::uint32_t>(unbiased + 127) << 23;
                    bits |= mantissa << 13;
                }
            } else if (exponent == 31) {
                bits |= 0x7f800000u | (mantissa << 13);
            } else {
                bits |= (exponent - 15u + 127u) << 23;
                bits |= mantissa << 13;
            }
            std::memcpy(&values[i], &bits, sizeof(bits));
        }
        return values;
    }();

static inline float fp16_to_fp32_table(std::uint16_t h) {
    return kFp16ToFp32Table[h];
}

static inline void get_scale_min_k4(int j, const std::uint8_t* q,
                                    std::uint8_t* d, std::uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static void prepare_q4k_block(const BlockQ4K& source, BlockQ4KPrepared& destination) {
    destination.d = source.d;
    destination.dmin = source.dmin;
    std::memcpy(destination.qs.data(), source.qs.data(), source.qs.size());
    for (int group = 0; group < 8; ++group) {
        get_scale_min_k4(group, source.scales.data(),
                         &destination.scale_min[group],
                         &destination.scale_min[group + 8]);
    }
}

static void prepare_q4k_scale_cache(const BlockQ4K& source, BlockQ4KScaleCache& destination) {
    for (int group = 0; group < 8; ++group) {
        get_scale_min_k4(group, source.scales.data(),
                         &destination.scale_min[group],
                         &destination.scale_min[group + 8]);
    }
}

static float dot_q4k_q8k_scalar(const BlockQ4K& x, const BlockQ8K& y) {
    const float d = y.d * fp16_to_fp32(x.d);
    const float dmin = -y.d * fp16_to_fp32(x.dmin);
    std::int64_t sum_scaled = 0;
    std::int64_t sum_min = 0;

    for (int group = 0; group < 8; ++group) {
        std::uint8_t scale, min;
        get_scale_min_k4(group, x.scales.data(), &scale, &min);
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
        sum_min += static_cast<std::int64_t>(min) * q8_sum;
    }

    return d * static_cast<float>(sum_scaled) +
           dmin * static_cast<float>(sum_min);
}

#if defined(RONIN_X86_TARGETS)
__attribute__((target("avx2")))
static float dot_q4k_q8k_avx2(const BlockQ4K& x, const BlockQ8K& y) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256i scaled_dot = _mm256_setzero_si256();
    std::int64_t sum_min = 0;

    for (int pair = 0; pair < 4; ++pair) {
        std::uint8_t scale0, min0, scale1, min1;
        get_scale_min_k4(pair * 2, x.scales.data(), &scale0, &min0);
        get_scale_min_k4(pair * 2 + 1, x.scales.data(), &scale1, &min1);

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

        const __m256i scale_low = _mm256_set1_epi16(static_cast<std::int16_t>(scale0));
        const __m256i scale_high = _mm256_set1_epi16(static_cast<std::int16_t>(scale1));
        __m256i dot_low = _mm256_maddubs_epi16(q4_low, q8_low);
        __m256i dot_high = _mm256_maddubs_epi16(q4_high, q8_high);
        dot_low = _mm256_madd_epi16(scale_low, dot_low);
        dot_high = _mm256_madd_epi16(scale_high, dot_high);
        scaled_dot = _mm256_add_epi32(
            scaled_dot, _mm256_add_epi32(dot_low, dot_high));

        const int group0 = pair * 2;
        const int group1 = group0 + 1;
        const int q8_sum0 = static_cast<int>(y.bsums[group0 * 2]) +
                            static_cast<int>(y.bsums[group0 * 2 + 1]);
        const int q8_sum1 = static_cast<int>(y.bsums[group1 * 2]) +
                            static_cast<int>(y.bsums[group1 * 2 + 1]);
        sum_min += static_cast<std::int64_t>(min0) * q8_sum0;
        sum_min += static_cast<std::int64_t>(min1) * q8_sum1;
    }

    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), scaled_dot);
    std::int64_t sum_scaled = 0;
    for (int lane = 0; lane < 8; ++lane) sum_scaled += lanes[lane];

    const float d = y.d * fp16_to_fp32(x.d);
    const float dmin = -y.d * fp16_to_fp32(x.dmin);
    return d * static_cast<float>(sum_scaled) +
           dmin * static_cast<float>(sum_min);
}


// Full-row GEMV primitive: retain vector accumulators across all K blocks.
// Unlike the block-dot helper above, it does not reduce eight SIMD lanes to a
// scalar after every 256 values; it applies each block scale and reduces once.
__attribute__((target("avx2,fma")))
static float dot_q4k_q8k_avx2_row(
    const BlockQ4K* weights, const BlockQ8K* activations, int block_count) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256 scaled_acc = _mm256_setzero_ps();
    float min_acc = 0.0f;

    for (int block = 0; block < block_count; ++block) {
        const BlockQ4K& x = weights[block];
        const BlockQ8K& y = activations[block];
        std::uint8_t scales[8];
        std::uint8_t mins[8];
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
                _mm256_set1_epi16(static_cast<std::int16_t>(scales[pair * 2])), dot_low);
            dot_high = _mm256_madd_epi16(
                _mm256_set1_epi16(static_cast<std::int16_t>(scales[pair * 2 + 1])), dot_high);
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

// Full-row variant with vectorized Q4_K scale/min unpacking and Q8_K
// block-sum correction. It keeps both dot and minimum accumulators live across K.
__attribute__((target("avx2,fma")))
static float dot_q4k_q8k_avx2_row_v2(
    const BlockQ4K* weights, const BlockQ8K* activations, int block_count) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256 scaled_acc = _mm256_setzero_ps();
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

        __m256i block_dot = _mm256_setzero_si256();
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
        }
        scaled_acc = _mm256_fmadd_ps(
            _mm256_set1_ps(d), _mm256_cvtepi32_ps(block_dot), scaled_acc);
    }

    alignas(32) float scaled_lanes[8];
    alignas(16) float min_lanes[4];
    _mm256_store_ps(scaled_lanes, scaled_acc);
    _mm_store_ps(min_lanes, min_acc);
    float result = 0.0f;
    for (float lane : scaled_lanes) result += lane;
    for (float lane : min_lanes) result += lane;
    return result;
}

__attribute__((target("avx2,fma")))
static float dot_q4k_q8k_avx2_row_v3_table(
    const BlockQ4K* weights, const BlockQ8K* activations, int block_count) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256 scaled_acc = _mm256_setzero_ps();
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

        const float d = y.d * fp16_to_fp32_table(x.d);
        const float dmin = -y.d * fp16_to_fp32_table(x.dmin);
        min_acc = _mm_fmadd_ps(
            _mm_set1_ps(dmin), _mm_cvtepi32_ps(min_products), min_acc);

        __m256i block_dot = _mm256_setzero_si256();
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
        }
        scaled_acc = _mm256_fmadd_ps(
            _mm256_set1_ps(d), _mm256_cvtepi32_ps(block_dot), scaled_acc);
    }

    alignas(32) float scaled_lanes[8];
    alignas(16) float min_lanes[4];
    _mm256_store_ps(scaled_lanes, scaled_acc);
    _mm_store_ps(min_lanes, min_acc);
    float result = 0.0f;
    for (float lane : scaled_lanes) result += lane;
    for (float lane : min_lanes) result += lane;
    return result;
}

// Full-row AVX2 candidate with vectorized scale shuffle and hardware FP16 conversion.
__attribute__((target("avx2,fma,f16c")))
static float dot_q4k_q8k_avx2_row_v5_shuffle(
    const BlockQ4K* weights, const BlockQ8K* activations, int block_count) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256 scaled_acc = _mm256_setzero_ps();
    __m128 min_acc = _mm_setzero_ps();
    static constexpr std::uint32_t kmask1 = 0x3f3f3f3f;
    static constexpr std::uint32_t kmask2 = 0x0f0f0f0f;
    static constexpr std::uint32_t kmask3 = 0x03030303;
    static constexpr auto shuffle_masks = [] {
        std::array<std::array<std::uint8_t, 32>, 8> masks{};
        for (int pair = 0; pair < 8; ++pair) {
            for (int lane = 0; lane < 16; ++lane) {
                masks[pair][lane * 2] = static_cast<std::uint8_t>(pair * 2);
                masks[pair][lane * 2 + 1] = static_cast<std::uint8_t>(pair * 2 + 1);
            }
        }
        return masks;
    }();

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
        const __m128i scale_bytes = _mm256_extracti128_si256(scales_and_mins, 0);
        const __m256i scales = _mm256_set_m128i(scale_bytes, scale_bytes);
        const __m128i q8_sums = _mm_hadd_epi16(
            _mm256_extracti128_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.bsums.data())), 0),
            _mm256_extracti128_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.bsums.data())), 1));
        const __m128i min_products = _mm_madd_epi16(
            _mm256_extracti128_si256(scales_and_mins, 1), q8_sums);

        const float d = y.d * _cvtsh_ss(x.d);
        const float dmin = -y.d * _cvtsh_ss(x.dmin);
        min_acc = _mm_fmadd_ps(
            _mm_set1_ps(dmin), _mm_cvtepi32_ps(min_products), min_acc);

        __m256i block_dot = _mm256_setzero_si256();
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i scale_l = _mm256_shuffle_epi8(
                scales, _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(shuffle_masks[pair * 2].data())));
            const __m256i scale_h = _mm256_shuffle_epi8(
                scales, _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(shuffle_masks[pair * 2 + 1].data())));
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
            dot_low = _mm256_madd_epi16(scale_l, dot_low);
            dot_high = _mm256_madd_epi16(scale_h, dot_high);
            block_dot = _mm256_add_epi32(
                block_dot, _mm256_add_epi32(dot_low, dot_high));
        }
        scaled_acc = _mm256_fmadd_ps(
            _mm256_set1_ps(d), _mm256_cvtepi32_ps(block_dot), scaled_acc);
    }

    alignas(32) float scaled_lanes[8];
    alignas(16) float min_lanes[4];
    _mm256_store_ps(scaled_lanes, scaled_acc);
    _mm_store_ps(min_lanes, min_acc);
    float result = 0.0f;
    for (float lane : scaled_lanes) result += lane;
    for (float lane : min_lanes) result += lane;
    return result;
}

__attribute__((target("avx2,fma,f16c")))
static float dot_q4k_q8k_avx2_row_v6_f16c_broadcast(
    const BlockQ4K* weights, const BlockQ8K* activations, int block_count) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256 scaled_acc = _mm256_setzero_ps();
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
        const std::uint8_t* scale_values =
            reinterpret_cast<const std::uint8_t*>(&unpacked[0]);
        const __m256i q8_sums_256 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(y.bsums.data()));
        const __m128i q8_sums = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8_sums_256, 0),
            _mm256_extracti128_si256(q8_sums_256, 1));
        const __m128i min_products = _mm_madd_epi16(
            _mm256_extracti128_si256(scales_and_mins, 1), q8_sums);

        const float d = y.d * _cvtsh_ss(x.d);
        const float dmin = -y.d * _cvtsh_ss(x.dmin);
        min_acc = _mm_fmadd_ps(
            _mm_set1_ps(dmin), _mm_cvtepi32_ps(min_products), min_acc);

        __m256i block_dot = _mm256_setzero_si256();
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i scale_l = _mm256_set1_epi16(
                static_cast<std::int16_t>(scale_values[pair * 2]));
            const __m256i scale_h = _mm256_set1_epi16(
                static_cast<std::int16_t>(scale_values[pair * 2 + 1]));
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
            dot_low = _mm256_madd_epi16(scale_l, dot_low);
            dot_high = _mm256_madd_epi16(scale_h, dot_high);
            block_dot = _mm256_add_epi32(
                block_dot, _mm256_add_epi32(dot_low, dot_high));
        }
        scaled_acc = _mm256_fmadd_ps(
            _mm256_set1_ps(d), _mm256_cvtepi32_ps(block_dot), scaled_acc);
    }

    alignas(32) float scaled_lanes[8];
    alignas(16) float min_lanes[4];
    _mm256_store_ps(scaled_lanes, scaled_acc);
    _mm_store_ps(min_lanes, min_acc);
    float result = 0.0f;
    for (float lane : scaled_lanes) result += lane;
    for (float lane : min_lanes) result += lane;
    return result;
}


__attribute__((target("avx2,fma,f16c")))
static float dot_q4k_q8k_avx2_row_v7_prepared(
    const BlockQ4KPrepared* weights, const BlockQ8K* activations, int block_count) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256 scaled_acc = _mm256_setzero_ps();
    __m128 min_acc = _mm_setzero_ps();
    static constexpr auto shuffle_masks = [] {
        std::array<std::array<std::uint8_t, 32>, 8> masks{};
        for (int pair = 0; pair < 8; ++pair) {
            for (int lane = 0; lane < 16; ++lane) {
                masks[pair][lane * 2] = static_cast<std::uint8_t>(pair * 2);
                masks[pair][lane * 2 + 1] = static_cast<std::uint8_t>(pair * 2 + 1);
            }
        }
        return masks;
    }();

    for (int block = 0; block < block_count; ++block) {
        const BlockQ4KPrepared& x = weights[block];
        const BlockQ8K& y = activations[block];
        const __m128i scale_min_bytes = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(x.scale_min.data()));
        const __m256i scales_and_mins = _mm256_cvtepu8_epi16(scale_min_bytes);
        const __m128i scale_bytes = _mm256_extracti128_si256(scales_and_mins, 0);
        const __m256i scales = _mm256_set_m128i(scale_bytes, scale_bytes);
        const __m256i q8_sums_256 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(y.bsums.data()));
        const __m128i q8_sums = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8_sums_256, 0),
            _mm256_extracti128_si256(q8_sums_256, 1));
        const __m128i min_products = _mm_madd_epi16(
            _mm256_extracti128_si256(scales_and_mins, 1), q8_sums);

        const float d = y.d * _cvtsh_ss(x.d);
        const float dmin = -y.d * _cvtsh_ss(x.dmin);
        min_acc = _mm_fmadd_ps(
            _mm_set1_ps(dmin), _mm_cvtepi32_ps(min_products), min_acc);

        __m256i block_dot = _mm256_setzero_si256();
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i scale_l = _mm256_shuffle_epi8(
                scales, _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(shuffle_masks[pair * 2].data())));
            const __m256i scale_h = _mm256_shuffle_epi8(
                scales, _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(shuffle_masks[pair * 2 + 1].data())));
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
            dot_low = _mm256_madd_epi16(scale_l, dot_low);
            dot_high = _mm256_madd_epi16(scale_h, dot_high);
            block_dot = _mm256_add_epi32(
                block_dot, _mm256_add_epi32(dot_low, dot_high));
        }
        scaled_acc = _mm256_fmadd_ps(
            _mm256_set1_ps(d), _mm256_cvtepi32_ps(block_dot), scaled_acc);
    }

    alignas(32) float scaled_lanes[8];
    alignas(16) float min_lanes[4];
    _mm256_store_ps(scaled_lanes, scaled_acc);
    _mm_store_ps(min_lanes, min_acc);
    float result = 0.0f;
    for (float lane : scaled_lanes) result += lane;
    for (float lane : min_lanes) result += lane;
    return result;
}

__attribute__((target("avx2,fma,f16c")))
static float dot_q4k_q8k_avx2_row_v8_scalesidecar(
    const BlockQ4K* weights, const BlockQ4KScaleCache* scale_cache,
    const BlockQ8K* activations, int block_count) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256 scaled_acc = _mm256_setzero_ps();
    __m128 min_acc = _mm_setzero_ps();
    static constexpr auto shuffle_masks = [] {
        std::array<std::array<std::uint8_t, 32>, 8> masks{};
        for (int pair = 0; pair < 8; ++pair) {
            for (int lane = 0; lane < 16; ++lane) {
                masks[pair][lane * 2] = static_cast<std::uint8_t>(pair * 2);
                masks[pair][lane * 2 + 1] = static_cast<std::uint8_t>(pair * 2 + 1);
            }
        }
        return masks;
    }();

    for (int block = 0; block < block_count; ++block) {
        const BlockQ4K& x = weights[block];
        const BlockQ4KScaleCache& prepared = scale_cache[block];
        const BlockQ8K& y = activations[block];
        const __m128i scale_min_bytes = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(prepared.scale_min.data()));
        const __m256i scales_and_mins = _mm256_cvtepu8_epi16(scale_min_bytes);
        const __m128i scale_bytes = _mm256_extracti128_si256(scales_and_mins, 0);
        const __m256i scales = _mm256_set_m128i(scale_bytes, scale_bytes);
        const __m256i q8_sums_256 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(y.bsums.data()));
        const __m128i q8_sums = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8_sums_256, 0),
            _mm256_extracti128_si256(q8_sums_256, 1));
        const __m128i min_products = _mm_madd_epi16(
            _mm256_extracti128_si256(scales_and_mins, 1), q8_sums);

        const float d = y.d * _cvtsh_ss(x.d);
        const float dmin = -y.d * _cvtsh_ss(x.dmin);
        min_acc = _mm_fmadd_ps(
            _mm_set1_ps(dmin), _mm_cvtepi32_ps(min_products), min_acc);

        __m256i block_dot = _mm256_setzero_si256();
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i scale_l = _mm256_shuffle_epi8(
                scales, _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(shuffle_masks[pair * 2].data())));
            const __m256i scale_h = _mm256_shuffle_epi8(
                scales, _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(shuffle_masks[pair * 2 + 1].data())));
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
            dot_low = _mm256_madd_epi16(scale_l, dot_low);
            dot_high = _mm256_madd_epi16(scale_h, dot_high);
            block_dot = _mm256_add_epi32(
                block_dot, _mm256_add_epi32(dot_low, dot_high));
        }
        scaled_acc = _mm256_fmadd_ps(
            _mm256_set1_ps(d), _mm256_cvtepi32_ps(block_dot), scaled_acc);
    }

    alignas(32) float scaled_lanes[8];
    alignas(16) float min_lanes[4];
    _mm256_store_ps(scaled_lanes, scaled_acc);
    _mm_store_ps(min_lanes, min_acc);
    float result = 0.0f;
    for (float lane : scaled_lanes) result += lane;
    for (float lane : min_lanes) result += lane;
    return result;
}

// Two output rows share Q8_K loads while keeping the complete K-row
// accumulators live. This uses fewer live SIMD registers than the four-row trial.
__attribute__((target("avx2,fma")))
static void dot_q4k_q8k_avx2_row_2way_shared_q8(
    const BlockQ4K* row0, const BlockQ4K* row1,
    const BlockQ8K* activations, int block_count, float* outputs) {
    const BlockQ4K* rows[2] = {row0, row1};
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256 scaled_acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    __m128 min_acc[2] = {_mm_setzero_ps(), _mm_setzero_ps()};
    static constexpr std::uint32_t kmask1 = 0x3f3f3f3f;
    static constexpr std::uint32_t kmask2 = 0x0f0f0f0f;
    static constexpr std::uint32_t kmask3 = 0x03030303;

    for (int block = 0; block < block_count; ++block) {
        const BlockQ8K& y = activations[block];
        const __m256i q8_sums_256 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(y.bsums.data()));
        const __m128i q8_sums = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8_sums_256, 0),
            _mm256_extracti128_si256(q8_sums_256, 1));
        std::uint8_t scales[2][8]{};
        float d[2]{};
        __m256i block_dot[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};

        for (int row = 0; row < 2; ++row) {
            const BlockQ4K& x = rows[row][block];
            std::uint32_t unpacked[4];
            std::memcpy(unpacked, x.scales.data(), 12);
            unpacked[3] = ((unpacked[2] >> 4) & kmask2) |
                          (((unpacked[1] >> 6) & kmask3) << 4);
            const std::uint32_t upper = unpacked[1] & kmask1;
            unpacked[1] = (unpacked[2] & kmask2) |
                          (((unpacked[0] >> 6) & kmask3) << 4);
            unpacked[2] = upper;
            unpacked[0] &= kmask1;
            std::memcpy(scales[row], unpacked, sizeof(scales[row]));

            const __m256i scales_and_mins = _mm256_cvtepu8_epi16(
                _mm_set_epi32(unpacked[3], unpacked[2], unpacked[1], unpacked[0]));
            const __m128i min_products = _mm_madd_epi16(
                _mm256_extracti128_si256(scales_and_mins, 1), q8_sums);
            const float dmin = -y.d * fp16_to_fp32_table(x.dmin);
            d[row] = y.d * fp16_to_fp32_table(x.d);
            min_acc[row] = _mm_fmadd_ps(
                _mm_set1_ps(dmin), _mm_cvtepi32_ps(min_products), min_acc[row]);
        }

        for (int pair = 0; pair < 4; ++pair) {
            const std::int8_t* q8 = y.qs.data() + pair * 64;
            const __m256i q8_low = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(q8));
            const __m256i q8_high = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(q8 + 32));
            for (int row = 0; row < 2; ++row) {
                const BlockQ4K& x = rows[row][block];
                const __m256i packed = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(x.qs.data() + pair * 32));
                const __m256i q4_low = _mm256_and_si256(packed, nibble_mask);
                const __m256i q4_high = _mm256_and_si256(
                    _mm256_srli_epi16(packed, 4), nibble_mask);
                __m256i dot_low = _mm256_maddubs_epi16(q4_low, q8_low);
                __m256i dot_high = _mm256_maddubs_epi16(q4_high, q8_high);
                dot_low = _mm256_madd_epi16(
                    _mm256_set1_epi16(static_cast<std::int16_t>(scales[row][pair * 2])),
                    dot_low);
                dot_high = _mm256_madd_epi16(
                    _mm256_set1_epi16(static_cast<std::int16_t>(scales[row][pair * 2 + 1])),
                    dot_high);
                block_dot[row] = _mm256_add_epi32(
                    block_dot[row], _mm256_add_epi32(dot_low, dot_high));
            }
        }
        for (int row = 0; row < 2; ++row) {
            scaled_acc[row] = _mm256_fmadd_ps(
                _mm256_set1_ps(d[row]), _mm256_cvtepi32_ps(block_dot[row]),
                scaled_acc[row]);
        }
    }

    for (int row = 0; row < 2; ++row) {
        alignas(32) float scaled_lanes[8];
        alignas(16) float min_lanes[4];
        _mm256_store_ps(scaled_lanes, scaled_acc[row]);
        _mm_store_ps(min_lanes, min_acc[row]);
        float result = 0.0f;
        for (float lane : scaled_lanes) result += lane;
        for (float lane : min_lanes) result += lane;
        outputs[row] = result;
    }
}

// Full-row AVX-512 VNNI path. Each 512-bit dot handles two adjacent
// 32-value Q4_K groups; lane scales are applied before accumulation.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static float dot_q4k_q8k_vnni_row(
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
static float dot_q4k_q8k_avx2_unroll2(const BlockQ4K& x, const BlockQ8K& y) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256i accum0 = _mm256_setzero_si256();
    __m256i accum1 = _mm256_setzero_si256();
    std::int64_t sum_min = 0;

    // Two independent dependency chains: decode two Q4_K subgroups while
    // the previous pair's integer dot product is accumulating.
    for (int pair = 0; pair < 4; ++pair) {
        std::uint8_t scale0, min0, scale1, min1;
        get_scale_min_k4(pair * 2, x.scales.data(), &scale0, &min0);
        get_scale_min_k4(pair * 2 + 1, x.scales.data(), &scale1, &min1);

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
            _mm256_set1_epi16(static_cast<std::int16_t>(scale0)), dot_low);
        dot_high = _mm256_madd_epi16(
            _mm256_set1_epi16(static_cast<std::int16_t>(scale1)), dot_high);
        const __m256i contribution = _mm256_add_epi32(dot_low, dot_high);
        if (pair & 1) accum1 = _mm256_add_epi32(accum1, contribution);
        else accum0 = _mm256_add_epi32(accum0, contribution);

        const int group0 = pair * 2;
        const int group1 = group0 + 1;
        const int q8_sum0 = static_cast<int>(y.bsums[group0 * 2]) +
                            static_cast<int>(y.bsums[group0 * 2 + 1]);
        const int q8_sum1 = static_cast<int>(y.bsums[group1 * 2]) +
                            static_cast<int>(y.bsums[group1 * 2 + 1]);
        sum_min += static_cast<std::int64_t>(min0) * q8_sum0;
        sum_min += static_cast<std::int64_t>(min1) * q8_sum1;
    }

    const __m256i total = _mm256_add_epi32(accum0, accum1);
    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), total);
    std::int64_t sum_scaled = 0;
    for (int lane = 0; lane < 8; ++lane) sum_scaled += lanes[lane];

    const float d = y.d * fp16_to_fp32(x.d);
    const float dmin = -y.d * fp16_to_fp32(x.dmin);
    return d * static_cast<float>(sum_scaled) +
           dmin * static_cast<float>(sum_min);
}


__attribute__((target("avx2")))
static float dot_q4k_q8k_avx2_unroll4(const BlockQ4K& x, const BlockQ8K& y) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256i accum0 = _mm256_setzero_si256();
    __m256i accum1 = _mm256_setzero_si256();
    __m256i accum2 = _mm256_setzero_si256();
    __m256i accum3 = _mm256_setzero_si256();
    std::int64_t sum_min = 0;

    // Four independent accumulators remove the loop-carried vector dependency.
    for (int pair = 0; pair < 4; ++pair) {
        std::uint8_t scale0, min0, scale1, min1;
        get_scale_min_k4(pair * 2, x.scales.data(), &scale0, &min0);
        get_scale_min_k4(pair * 2 + 1, x.scales.data(), &scale1, &min1);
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
            _mm256_set1_epi16(static_cast<std::int16_t>(scale0)), dot_low);
        dot_high = _mm256_madd_epi16(
            _mm256_set1_epi16(static_cast<std::int16_t>(scale1)), dot_high);
        const __m256i contribution = _mm256_add_epi32(dot_low, dot_high);
        switch (pair) {
            case 0: accum0 = _mm256_add_epi32(accum0, contribution); break;
            case 1: accum1 = _mm256_add_epi32(accum1, contribution); break;
            case 2: accum2 = _mm256_add_epi32(accum2, contribution); break;
            default: accum3 = _mm256_add_epi32(accum3, contribution); break;
        }
        const int group0 = pair * 2;
        const int group1 = group0 + 1;
        const int q8_sum0 = static_cast<int>(y.bsums[group0 * 2]) +
                            static_cast<int>(y.bsums[group0 * 2 + 1]);
        const int q8_sum1 = static_cast<int>(y.bsums[group1 * 2]) +
                            static_cast<int>(y.bsums[group1 * 2 + 1]);
        sum_min += static_cast<std::int64_t>(min0) * q8_sum0;
        sum_min += static_cast<std::int64_t>(min1) * q8_sum1;
    }

    const __m256i total = _mm256_add_epi32(
        _mm256_add_epi32(accum0, accum1),
        _mm256_add_epi32(accum2, accum3));
    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), total);
    std::int64_t sum_scaled = 0;
    for (int lane = 0; lane < 8; ++lane) sum_scaled += lanes[lane];
    const float d = y.d * fp16_to_fp32(x.d);
    const float dmin = -y.d * fp16_to_fp32(x.dmin);
    return d * static_cast<float>(sum_scaled) +
           dmin * static_cast<float>(sum_min);
}


__attribute__((target("avx2")))
static void dot_q4k_q8k_avx2_4row(const BlockQ4K* weights,
                                  const BlockQ8K& activations,
                                  float* outputs) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256i accum[4] = {
        _mm256_setzero_si256(), _mm256_setzero_si256(),
        _mm256_setzero_si256(), _mm256_setzero_si256()
    };
    std::int64_t sum_min[4] = {0, 0, 0, 0};

    // Load each activation slice once, then reuse it for four output rows.
    for (int pair = 0; pair < 4; ++pair) {
        const std::int8_t* q8 = activations.qs.data() + pair * 64;
        const __m256i q8_low = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(q8));
        const __m256i q8_high = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(q8 + 32));
        const int group0 = pair * 2;
        const int group1 = group0 + 1;
        const int q8_sum0 = static_cast<int>(activations.bsums[group0 * 2]) +
                            static_cast<int>(activations.bsums[group0 * 2 + 1]);
        const int q8_sum1 = static_cast<int>(activations.bsums[group1 * 2]) +
                            static_cast<int>(activations.bsums[group1 * 2 + 1]);

        for (int row = 0; row < 4; ++row) {
            std::uint8_t scale0, min0, scale1, min1;
            get_scale_min_k4(group0, weights[row].scales.data(), &scale0, &min0);
            get_scale_min_k4(group1, weights[row].scales.data(), &scale1, &min1);
            const __m256i packed = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(weights[row].qs.data() + pair * 32));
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
        const float d = activations.d * fp16_to_fp32(weights[row].d);
        const float dmin = -activations.d * fp16_to_fp32(weights[row].dmin);
        outputs[row] = d * static_cast<float>(sum_scaled) +
                       dmin * static_cast<float>(sum_min[row]);
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni")))
static float dot_q4k_q8k_vnni(const BlockQ4K& x, const BlockQ8K& y) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m512i scaled_dot = _mm512_setzero_si512();
    std::int64_t sum_min = 0;

    for (int pair = 0; pair < 4; ++pair) {
        std::uint8_t scale0, min0, scale1, min1;
        get_scale_min_k4(pair * 2, x.scales.data(), &scale0, &min0);
        get_scale_min_k4(pair * 2 + 1, x.scales.data(), &scale1, &min1);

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

        __m512i q4_u8 = _mm512_castsi256_si512(q4_low);
        q4_u8 = _mm512_inserti64x4(q4_u8, q4_high, 1);
        __m512i q8_s8 = _mm512_castsi256_si512(q8_low);
        q8_s8 = _mm512_inserti64x4(q8_s8, q8_high, 1);

        const __m512i pair_dot = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(), q4_u8, q8_s8);
        const __m512i scale_vector = _mm512_setr_epi32(
            scale0, scale0, scale0, scale0, scale0, scale0, scale0, scale0,
            scale1, scale1, scale1, scale1, scale1, scale1, scale1, scale1);
        scaled_dot = _mm512_add_epi32(
            scaled_dot, _mm512_mullo_epi32(pair_dot, scale_vector));

        const int group0 = pair * 2;
        const int group1 = group0 + 1;
        const int q8_sum0 = static_cast<int>(y.bsums[group0 * 2]) +
                            static_cast<int>(y.bsums[group0 * 2 + 1]);
        const int q8_sum1 = static_cast<int>(y.bsums[group1 * 2]) +
                            static_cast<int>(y.bsums[group1 * 2 + 1]);
        sum_min += static_cast<std::int64_t>(min0) * q8_sum0;
        sum_min += static_cast<std::int64_t>(min1) * q8_sum1;
    }

    const std::int32_t sum_scaled = _mm512_reduce_add_epi32(scaled_dot);
    const float d = y.d * fp16_to_fp32(x.d);
    const float dmin = -y.d * fp16_to_fp32(x.dmin);
    return d * static_cast<float>(sum_scaled) +
           dmin * static_cast<float>(sum_min);
}
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni")))
static void dot_q4k_q8k_vnni_4row(const BlockQ4K* weights,
                                  const BlockQ8K& activations,
                                  float* outputs) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m512i accum[4] = {
        _mm512_setzero_si512(), _mm512_setzero_si512(),
        _mm512_setzero_si512(), _mm512_setzero_si512()
    };
    std::int64_t sum_min[4] = {0, 0, 0, 0};

    // Reuse each Q8_K activation slice across four output rows.
    for (int pair = 0; pair < 4; ++pair) {
        const std::int8_t* q8 = activations.qs.data() + pair * 64;
        const __m256i q8_low = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(q8));
        const __m256i q8_high = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(q8 + 32));
        __m512i q8_s8 = _mm512_castsi256_si512(q8_low);
        q8_s8 = _mm512_inserti64x4(q8_s8, q8_high, 1);

        const int group0 = pair * 2;
        const int group1 = group0 + 1;
        const int q8_sum0 = static_cast<int>(activations.bsums[group0 * 2]) +
                            static_cast<int>(activations.bsums[group0 * 2 + 1]);
        const int q8_sum1 = static_cast<int>(activations.bsums[group1 * 2]) +
                            static_cast<int>(activations.bsums[group1 * 2 + 1]);

        for (int row = 0; row < 4; ++row) {
            std::uint8_t scale0, min0, scale1, min1;
            get_scale_min_k4(group0, weights[row].scales.data(), &scale0, &min0);
            get_scale_min_k4(group1, weights[row].scales.data(), &scale1, &min1);
            const __m256i packed = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(weights[row].qs.data() + pair * 32));
            const __m256i low = _mm256_and_si256(packed, nibble_mask);
            const __m256i high = _mm256_and_si256(
                _mm256_srli_epi16(packed, 4), nibble_mask);
            __m512i q4_u8 = _mm512_castsi256_si512(low);
            q4_u8 = _mm512_inserti64x4(q4_u8, high, 1);
            const __m512i dot = _mm512_dpbusd_epi32(
                _mm512_setzero_si512(), q4_u8, q8_s8);
            const __m512i scales = _mm512_setr_epi32(
                scale0, scale0, scale0, scale0, scale0, scale0, scale0, scale0,
                scale1, scale1, scale1, scale1, scale1, scale1, scale1, scale1);
            accum[row] = _mm512_add_epi32(
                accum[row], _mm512_mullo_epi32(dot, scales));
            sum_min[row] += static_cast<std::int64_t>(min0) * q8_sum0 +
                            static_cast<std::int64_t>(min1) * q8_sum1;
        }
    }

    for (int row = 0; row < 4; ++row) {
        const std::int32_t sum_scaled = _mm512_reduce_add_epi32(accum[row]);
        const float d = activations.d * fp16_to_fp32(weights[row].d);
        const float dmin = -activations.d * fp16_to_fp32(weights[row].dmin);
        outputs[row] = d * static_cast<float>(sum_scaled) +
                       dmin * static_cast<float>(sum_min[row]);
    }
}
#endif

// Scalar multi-row fallback. The selected four-row kernel is a distinct
// dispatch point from the per-row dot product: the fastest ISA for one row
// is not necessarily the fastest activation-reuse kernel.
static void dot_q4k_q8k_scalar_4row(const BlockQ4K* weights,
                                   const BlockQ8K& activations,
                                   float* outputs) {
    for (int row = 0; row < 4; ++row)
        outputs[row] = dot_q4k_q8k_scalar(weights[row], activations);
}

using Q4K4RowFn = void (*)(const BlockQ4K*, const BlockQ8K&, float*);

// Per-kernel runtime dispatch. The selector is deliberately independent of
// CPUID so its fallback ordering can be unit-tested without executing SIMD.
struct CpuFeatures {
    bool avx2 = false;
    bool avx512_vnni = false;
};

using Q4KDotFn = float (*)(const BlockQ4K&, const BlockQ8K&);

static CpuFeatures detect_cpu_features() {
    CpuFeatures features{};
#if defined(RONIN_X86_TARGETS)
    __builtin_cpu_init();
    features.avx2 = __builtin_cpu_supports("avx2");
    features.avx512_vnni = __builtin_cpu_supports("avx512f") &&
                           __builtin_cpu_supports("avx512bw") &&
                           __builtin_cpu_supports("avx512dq") &&
                           __builtin_cpu_supports("avx512vnni");
#endif
    return features;
}

static Q4KDotFn select_q4k_dot(CpuFeatures features) {
#if defined(RONIN_X86_TARGETS)
    // Same-host full-projection comparisons show the current AVX2 fused-row
    // path is substantially faster than our VNNI candidate. The block-dot
    // VNNI kernel also loses to GGML's AVX2 path on tested VNNI-capable CPUs.
    // Prefer AVX2 when present; keep VNNI only as a fallback experiment.
    if (features.avx2) return dot_q4k_q8k_avx2;
    if (features.avx512_vnni) return dot_q4k_q8k_vnni;
#else
    (void) features;
#endif
    return dot_q4k_q8k_scalar;
}

// Shape-specific dispatch: current multi-row measurements favor AVX2's
// shared-activation kernel over VNNI on the tested Intel hosts and slightly
// on EPYC 9V45. Keep the VNNI four-row implementation available for A/B,
// but do not assume the widest ISA is the best four-row kernel.
static Q4K4RowFn select_q4k_4row(CpuFeatures features) {
#if defined(RONIN_X86_TARGETS)
    if (features.avx2) return dot_q4k_q8k_avx2_4row;
#else
    (void) features;
#endif
    return dot_q4k_q8k_scalar_4row;
}

static const char* selected_q4k_4row_backend(CpuFeatures features) {
#if defined(RONIN_X86_TARGETS)
    if (features.avx2) return "avx2_shared4";
#else
    (void) features;
#endif
    return "scalar4";
}

static const char* selected_q4k_backend(CpuFeatures features) {
#if defined(RONIN_X86_TARGETS)
    if (features.avx2) return "avx2";
    if (features.avx512_vnni) return "avx512_vnni_experimental_fallback";
#else
    (void) features;
#endif
    return "scalar";
}

#ifndef RONIN_Q4K_NO_MAIN
int main(int argc, char** argv) {
    const int iterations = argc > 1 ? std::max(1000, std::atoi(argv[1])) : 200000;
    constexpr int kCases = 32;
    std::mt19937 rng(424242);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> activation_dist(-127, 127);

    std::array<BlockQ4K, kCases> q4{};
    std::array<BlockQ8K, kCases> q8{};

    for (int c = 0; c < kCases; ++c) {
        q4[c].d = 0x2c00;
        q4[c].dmin = 0x2800;
        for (auto& v : q4[c].scales) v = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& v : q4[c].qs) v = static_cast<std::uint8_t>(byte_dist(rng));

        q8[c].d = 0.015625f;
        for (auto& v : q8[c].qs) v = static_cast<std::int8_t>(activation_dist(rng));
        for (int group = 0; group < 16; ++group) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += q8[c].qs[group * 16 + i];
            q8[c].bsums[group] = static_cast<std::int16_t>(sum);
        }
    }

    const CpuFeatures cpu_features = detect_cpu_features();
    const bool has_avx2 = cpu_features.avx2;
    const bool has_vnni = cpu_features.avx512_vnni;
    const Q4KDotFn dispatched_kernel = select_q4k_dot(cpu_features);
    std::cout << "cpu_dispatch,selected=" << selected_q4k_backend(cpu_features) << "\n";
#if defined(RONIN_X86_TARGETS)
    if (has_avx2) {
        for (int c = 0; c < kCases; ++c) {
            const float ref = dot_q4k_q8k_scalar(q4[c], q8[c]);
            const float got = dot_q4k_q8k_avx2(q4[c], q8[c]);
            if (std::fabs(ref - got) > 1e-3f * std::max(1.0f, std::fabs(ref))) {
                std::cerr << "Q4_K AVX2 parity failure at case " << c
                          << ": scalar=" << ref << " avx2=" << got << "\\n";
                return 2;
            }
        }
    }
    if (has_avx2) {
        for (int c = 0; c < kCases; ++c) {
            const float ref = dot_q4k_q8k_scalar(q4[c], q8[c]);
            const float got = dot_q4k_q8k_avx2_unroll2(q4[c], q8[c]);
            if (std::fabs(ref - got) > 1e-3f * std::max(1.0f, std::fabs(ref))) {
                std::cerr << "Q4_K AVX2 unroll2 parity failure at case " << c
                          << ": scalar=" << ref << " unroll2=" << got << "\\n";
                return 2;
            }
        }
    }
    if (has_avx2) {
        for (int c = 0; c < kCases; ++c) {
            const float ref = dot_q4k_q8k_scalar(q4[c], q8[c]);
            const float got = dot_q4k_q8k_avx2_unroll4(q4[c], q8[c]);
            if (std::fabs(ref - got) > 1e-3f * std::max(1.0f, std::fabs(ref))) {
                std::cerr << "Q4_K AVX2 unroll4 parity failure at case " << c
                          << ": scalar=" << ref << " unroll4=" << got << "\\n";
                return 2;
            }
        }
    }
    if (has_avx2) {
        for (int base = 0; base < kCases; base += 4) {
            float got[4];
            dot_q4k_q8k_avx2_4row(q4.data() + base, q8[base], got);
            for (int row = 0; row < 4; ++row) {
                const float ref = dot_q4k_q8k_scalar(q4[base + row], q8[base]);
                if (std::fabs(ref - got[row]) > 1e-3f * std::max(1.0f, std::fabs(ref))) {
                    std::cerr << "Q4_K AVX2 4-row parity failure at case "
                              << base + row << "\\n";
                    return 2;
                }
            }
        }
    }
    if (has_vnni) {
        for (int c = 0; c < kCases; ++c) {
            const float ref = dot_q4k_q8k_scalar(q4[c], q8[c]);
            const float got = dot_q4k_q8k_vnni(q4[c], q8[c]);
            if (std::fabs(ref - got) > 1e-3f * std::max(1.0f, std::fabs(ref))) {
                std::cerr << "Q4_K VNNI parity failure at case " << c
                          << ": scalar=" << ref << " vnni=" << got << "\n";
                return 2;
            }
        }
    }
#endif

    volatile float sink = 0.0f;
    auto bench = [&](auto kernel, const char* name) {
        for (int i = 0; i < kCases; ++i) (void) kernel(q4[i], q8[i]);
        std::array<double, 3> samples{};
        float checksum = 0.0f;
        for (int rep = 0; rep < 3; ++rep) {
            const auto start = std::chrono::steady_clock::now();
            float sum = 0.0f;
            for (int i = 0; i < iterations; ++i) {
                const int idx = (i * 13 + rep) & (kCases - 1);
                sum += kernel(q4[idx], q8[idx]);
            }
            const auto stop = std::chrono::steady_clock::now();
            samples[rep] = std::chrono::duration<double, std::nano>(stop - start).count() / iterations;
            checksum += sum;
        }
        std::sort(samples.begin(), samples.end());
        sink = checksum;
        std::cout << name << ",iterations=" << iterations
                  << ",repetitions=3,median_ns_per_block=" << samples[1]
                  << ",p90_ns_per_block=" << samples[2]
                  << ",median_blocks_per_second=" << (1e9 / samples[1])
                  << ",checksum=" << checksum << "\n";
    };


    auto bench_four_rows = [&](bool batched) {
        std::array<double, 3> samples{};
        float checksum = 0.0f;
        for (int rep = 0; rep < 3; ++rep) {
            const auto start = std::chrono::steady_clock::now();
            float sum = 0.0f;
            for (int i = 0; i < iterations; ++i) {
                const int base = ((i * 4 + rep * 4) & (kCases - 1));
                float out[4];
                if (batched) {
                    dot_q4k_q8k_avx2_4row(q4.data() + base, q8[base], out);
                } else {
                    for (int row = 0; row < 4; ++row)
                        out[row] = dot_q4k_q8k_avx2(q4[base + row], q8[base]);
                }
                sum += out[0] + out[1] + out[2] + out[3];
            }
            const auto stop = std::chrono::steady_clock::now();
            samples[rep] = std::chrono::duration<double, std::nano>(stop - start).count() /
                           (iterations * 4);
            checksum += sum;
        }
        std::sort(samples.begin(), samples.end());
        std::cout << (batched ? "q4k_q8k_avx2_4row_shared_activation" :
                                "q4k_q8k_avx2_4row_individual")
                  << ",iterations=" << iterations
                  << ",repetitions=3,median_ns_per_output_block=" << samples[1]
                  << ",p90_ns_per_output_block=" << samples[2]
                  << ",median_output_blocks_per_second=" << (1e9 / samples[1])
                  << ",checksum=" << checksum << "\\n";
    };
    bench(dot_q4k_q8k_scalar, "q4k_q8k_scalar");
    bench(dispatched_kernel, "q4k_q8k_runtime_dispatch");
#if defined(RONIN_X86_TARGETS)
    if (has_avx2) {
        bench_four_rows(false);
        bench_four_rows(true);
        bench(dot_q4k_q8k_avx2, "q4k_q8k_avx2");
        bench(dot_q4k_q8k_avx2_unroll2, "q4k_q8k_avx2_unroll2");
        bench(dot_q4k_q8k_avx2_unroll4, "q4k_q8k_avx2_unroll4");
    } else {
        std::cout << "q4k_q8k_avx2,unavailable=1\\n";
    }
    if (has_vnni) {
        bench(dot_q4k_q8k_vnni, "q4k_q8k_avx512_vnni");
    } else {
        std::cout << "q4k_q8k_avx512_vnni,unavailable=1\n";
    }
#else
    std::cout << "q4k_q8k_avx512_vnni,unavailable=1\n";
#endif
    (void) sink;
    return 0;
}
#endif  // RONIN_Q4K_NO_MAIN
