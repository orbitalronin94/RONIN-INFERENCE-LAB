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
    alignas(32) std::int8_t q[32];
    for (int i = 0; i < 16; ++i) {
        q[i] = static_cast<std::int8_t>((b.qs[i] & 0x0f) - 8);
        q[i + 16] = static_cast<std::int8_t>((b.qs[i] >> 4) - 8);
    }

    const __m256 scale = _mm256_set1_ps(b.scale);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < 32; i += 8) {
        const __m128i qi8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i));
        const __m256i qi32 = _mm256_cvtepi8_epi32(qi8);
        const __m256 qf = _mm256_mul_ps(_mm256_cvtepi32_ps(qi32), scale);
        const __m256 xv = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(qf, xv, acc);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc);
    float sum = 0.0f;
    for (float v : lanes) sum += v;
    return sum;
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

    volatile float sink = 0.0f;
    auto bench = [&](auto kernel, const char* name) {
        const auto start = std::chrono::steady_clock::now();
        float sum = 0.0f;
        for (int i = 0; i < iterations; ++i) sum += kernel(block, x.data());
        const auto stop = std::chrono::steady_clock::now();
        sink = sum;
        const double ns = std::chrono::duration<double, std::nano>(stop - start).count() / iterations;
        std::cout << name << ",iterations=" << iterations
                  << ",ns_per_block=" << ns
                  << ",blocks_per_second=" << (1e9 / ns)
                  << ",checksum=" << sum << "\n";
    };

    bench(dot_scalar, "scalar");
#if defined(__AVX2__)
    bench(dot_avx2, "avx2");
#else
    std::cout << "avx2,unavailable=1\n";
#endif
    (void)sink;
    return 0;
}
