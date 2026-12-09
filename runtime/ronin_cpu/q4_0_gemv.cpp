// Experimental Q4_0 fused-dequant dot-product kernel.
// This is a kernel microbenchmark, not a complete GGUF/Transformer runtime.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

struct BlockQ4_0 {
    float scale;
    std::array<std::uint8_t, 16> qs;
};

static float dot_scalar(const BlockQ4_0& b, const float* x) {
    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int lo = static_cast<int>(b.qs[i] & 0x0f) - 8;
        const int hi = static_cast<int>(b.qs[i] >> 4) - 8;
        sum += (static_cast<float>(lo) * b.scale) * x[i];
        sum += (static_cast<float>(hi) * b.scale) * x[i + 16];
    }
    return sum;
}

#if defined(__AVX2__)
static float dot_avx2(const BlockQ4_0& b, const float* x) {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.qs.data()));
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m256 scale = _mm256_set1_ps(b.scale);
    const __m256i offset = _mm256_set1_epi32(8);
    __m256 acc_lo = _mm256_setzero_ps();
    __m256 acc_hi = _mm256_setzero_ps();

    // Each 8-byte slice expands to eight low-nibble and eight high-nibble weights.
    for (int chunk = 0; chunk < 2; ++chunk) {
        const __m128i bytes = _mm_srli_si128(packed, chunk * 8);
        const __m128i low_nibbles = _mm_and_si128(bytes, mask);
        const __m128i high_nibbles = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
        const __m256i qlo_i32 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(low_nibbles), offset);
        const __m256i qhi_i32 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(high_nibbles), offset);
        const __m256 qlo = _mm256_mul_ps(_mm256_cvtepi32_ps(qlo_i32), scale);
        const __m256 qhi = _mm256_mul_ps(_mm256_cvtepi32_ps(qhi_i32), scale);
        acc_lo = _mm256_fmadd_ps(qlo, _mm256_loadu_ps(x + chunk * 8), acc_lo);
        acc_hi = _mm256_fmadd_ps(qhi, _mm256_loadu_ps(x + 16 + chunk * 8), acc_hi);
    }

    alignas(32) float lanes_lo[8], lanes_hi[8];
    _mm256_store_ps(lanes_lo, acc_lo);
    _mm256_store_ps(lanes_hi, acc_hi);
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) sum += lanes_lo[i] + lanes_hi[i];
    return sum;
}
#endif

#if defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512bw,fma")))
static float dot_avx512(const BlockQ4_0& b, const float* x) {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.qs.data()));
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m128i low = _mm_and_si128(packed, mask);
    const __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    const __m512i offset = _mm512_set1_epi32(8);
    const __m512 scale = _mm512_set1_ps(b.scale);

    const __m512i qlo_i32 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(low), offset);
    const __m512i qhi_i32 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(high), offset);
    const __m512 qlo = _mm512_mul_ps(_mm512_cvtepi32_ps(qlo_i32), scale);
    const __m512 qhi = _mm512_mul_ps(_mm512_cvtepi32_ps(qhi_i32), scale);

    const __m512 acc_lo = _mm512_mul_ps(qlo, _mm512_loadu_ps(x));
    const __m512 acc_hi = _mm512_mul_ps(qhi, _mm512_loadu_ps(x + 16));
    return _mm512_reduce_add_ps(_mm512_add_ps(acc_lo, acc_hi));
}
#endif

int main(int argc, char** argv) {
    const int iterations = argc > 1 ? std::max(1000, std::atoi(argv[1])) : 2000000;
    std::mt19937 rng(424242);
    std::uniform_int_distribution<int> nibble(0, 255);
    std::uniform_real_distribution<float> values(-1.0f, 1.0f);

    BlockQ4_0 block{};
    block.scale = 0.125f;
    std::array<float, 32> x{};
    for (auto& v : block.qs) v = static_cast<std::uint8_t>(nibble(rng));
    for (auto& v : x) v = values(rng);

    const float reference = dot_scalar(block, x.data());
#if defined(__AVX2__)
    const float vectorized = dot_avx2(block, x.data());
    if (std::fabs(reference - vectorized) > 1e-4f) {
        std::cerr << "AVX2 parity failure: " << reference << " vs " << vectorized << "\n";
        return 2;
    }
#endif
#if defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__))
    const bool has_avx512 = __builtin_cpu_supports("avx512f") &&
                            __builtin_cpu_supports("avx512bw") &&
                            __builtin_cpu_supports("fma");
    if (has_avx512) {
        const float vectorized512 = dot_avx512(block, x.data());
        if (std::fabs(reference - vectorized512) > 1e-4f) {
            std::cerr << "AVX-512 parity failure: " << reference << " vs " << vectorized512 << "\n";
            return 3;
        }
    }
#endif

    volatile float sink = 0.0f;
    auto bench = [&](auto kernel, const char* name) {
        (void) kernel(block, x.data()); // warmup
        std::array<double, 3> samples{};
        float checksum = 0.0f;
        for (int rep = 0; rep < 3; ++rep) {
            const auto start = std::chrono::steady_clock::now();
            float sum = 0.0f;
            for (int i = 0; i < iterations; ++i) sum += kernel(block, x.data());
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

    bench(dot_scalar, "scalar");
#if defined(__AVX2__)
    bench(dot_avx2, "avx2");
#else
    std::cout << "avx2,unavailable=1\n";
#endif
#if defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__))
    if (has_avx512) {
        bench(dot_avx512, "avx512");
    } else {
        std::cout << "avx512,unavailable=1\n";
    }
#endif
    (void)sink;
    return 0;
}
