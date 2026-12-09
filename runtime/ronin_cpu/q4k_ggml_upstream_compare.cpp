// Same-host Q4_K x Q8_K projection comparison against the pinned upstream GGML kernel.
// The GGML function is called from the exact pinned llama.cpp build; RoninCPU code is
// compared on identical quantized blocks and activations. This is a kernel/operator
// benchmark, not an end-to-end LLM inference claim.
#define RONIN_Q4K_NO_MAIN
#include "q4_k_vnni.cpp"
#include "q4_k_layout.h"
#include "ggml-cpu/quants.h"
#include "ggml-quants.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#if defined(RONIN_X86_TARGETS)
#include <cpuid.h>
#endif

namespace {
constexpr int kRows = 4096;
constexpr int kK = 4096;
constexpr int kBlocks = kK / 256;
constexpr int kRepetitions = 31;

static_assert(sizeof(BlockQ4K) == sizeof(block_q4_K), "Q4_K layout size differs from pinned GGML");
static_assert(sizeof(BlockQ4KPrepared) == 148, "prepared Q4_K layout size mismatch");
static_assert(sizeof(BlockQ8K) == sizeof(block_q8_K), "Q8_K layout size differs from pinned GGML");
static_assert(offsetof(BlockQ4K, d) == offsetof(block_q4_K, d), "Q4_K d offset mismatch");
static_assert(offsetof(BlockQ4K, dmin) == offsetof(block_q4_K, dmin), "Q4_K dmin offset mismatch");
static_assert(offsetof(BlockQ4K, scales) == offsetof(block_q4_K, scales), "Q4_K scales offset mismatch");
static_assert(offsetof(BlockQ4K, qs) == offsetof(block_q4_K, qs), "Q4_K qs offset mismatch");
static_assert(offsetof(BlockQ8K, d) == offsetof(block_q8_K, d), "Q8_K d offset mismatch");
static_assert(offsetof(BlockQ8K, qs) == offsetof(block_q8_K, qs), "Q8_K qs offset mismatch");
static_assert(offsetof(BlockQ8K, bsums) == offsetof(block_q8_K, bsums), "Q8_K bsums offset mismatch");

struct Projection {
    std::vector<BlockQ4K> row_major;
    std::vector<BlockQ4K> block_major;
    std::vector<BlockQ4KPrepared> prepared_row_major;
    std::array<BlockQ8K, kBlocks> activations{};
    // Separate real GGML objects avoid strict-aliasing violations when calling
    // upstream C kernels. The byte layouts are checked above and copied exactly.
    std::vector<block_q4_K> ggml_row_major;
    std::array<block_q8_K, kBlocks> ggml_activations{};
};

bool check_fp16_table() {
    for (std::uint32_t h = 0; h <= 0xffffu; ++h) {
        const float reference = fp16_to_fp32(static_cast<std::uint16_t>(h));
        const float candidate = fp16_to_fp32_table(static_cast<std::uint16_t>(h));
        if (std::isnan(reference)) {
            if (!std::isnan(candidate)) {
                std::cerr << "FP16 table NaN mismatch h=" << h << '\n';
                return false;
            }
        } else if (reference != candidate) {
            std::cerr << "FP16 table mismatch h=" << h
                      << " reference=" << reference
                      << " candidate=" << candidate << '\n';
            return false;
        }
    }
    return true;
}

const char* detect_cpu_vendor() {
#if defined(RONIN_X86_TARGETS)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
        char vendor[13]{};
        std::memcpy(vendor, &ebx, 4);
        std::memcpy(vendor + 4, &edx, 4);
        std::memcpy(vendor + 8, &ecx, 4);
        if (std::strcmp(vendor, "AuthenticAMD") == 0) return "AuthenticAMD";
        if (std::strcmp(vendor, "GenuineIntel") == 0) return "GenuineIntel";
    }
#endif
    return "unknown";
}

void fill_projection(Projection& p) {
    std::mt19937 rng(20261209);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> activation_dist(-127, 127);
    p.row_major.resize(static_cast<std::size_t>(kRows) * kBlocks);
    for (auto& w : p.row_major) {
        w.d = 0x2c00;     // finite FP16 scale
        w.dmin = 0x2800;  // finite FP16 minimum scale
        for (auto& v : w.scales) v = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& v : w.qs) v = static_cast<std::uint8_t>(byte_dist(rng));
    }
    for (auto& a : p.activations) {
        a.d = 0.015625f;
        for (auto& v : a.qs) v = static_cast<std::int8_t>(activation_dist(rng));
        for (int group = 0; group < 16; ++group) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += a.qs[group * 16 + i];
            a.bsums[group] = static_cast<std::int16_t>(sum);
        }
    }
    p.ggml_row_major.resize(p.row_major.size());
    std::memcpy(p.ggml_row_major.data(), p.row_major.data(),
                p.row_major.size() * sizeof(BlockQ4K));
    std::memcpy(p.ggml_activations.data(), p.activations.data(),
                p.activations.size() * sizeof(BlockQ8K));
}

double prepare_q4k_scales(Projection& p) {
    const auto start = std::chrono::steady_clock::now();
    p.prepared_row_major.resize(p.row_major.size());
    for (std::size_t i = 0; i < p.row_major.size(); ++i)
        prepare_q4k_block(p.row_major[i], p.prepared_row_major[i]);
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

double pack_block_major(Projection& p) {
    const auto start = std::chrono::steady_clock::now();
    if (!pack_q4k_row_major_to_block_major(p.row_major, kRows, kBlocks, p.block_major)) {
        std::cerr << "RoninCPU block-major pack failed\n";
        return -1.0;
    }
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

std::vector<float> run_ggml_upstream(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    const auto* activations = p.ggml_activations.data();
    for (int row = 0; row < kRows; ++row) {
        const auto* weights = p.ggml_row_major.data() + static_cast<std::size_t>(row) * kBlocks;
        // Upstream x86 implementation requires nrc == 1 and reduces the complete K row.
        ggml_vec_dot_q4_K_q8_K(
            kK, &out[row], sizeof(float), weights, sizeof(block_q4_K),
            activations, sizeof(block_q8_K), 1);
    }
    return out;
}

std::vector<float> run_ggml_generic(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    const auto* activations = p.ggml_activations.data();
    for (int row = 0; row < kRows; ++row) {
        const auto* weights = p.ggml_row_major.data() + static_cast<std::size_t>(row) * kBlocks;
        ggml_vec_dot_q4_K_q8_K_generic(
            kK, &out[row], sizeof(float), weights, sizeof(block_q4_K),
            activations, sizeof(block_q8_K), 1);
    }
    return out;
}

std::vector<float> run_ronin_row_major(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row) {
        for (int b = 0; b < kBlocks; ++b) {
            out[row] += dot_q4k_q8k_avx2(
                p.row_major[static_cast<std::size_t>(row) * kBlocks + b],
                p.activations[b]);
        }
    }
    return out;
}

std::vector<float> run_ronin_avx2_fused_row_major(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row) {
        out[row] = dot_q4k_q8k_avx2_row(
            p.row_major.data() + static_cast<std::size_t>(row) * kBlocks,
            p.activations.data(), kBlocks);
    }
    return out;
}

std::vector<float> run_ronin_avx2_fused_row_v2(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row) {
        out[row] = dot_q4k_q8k_avx2_row_v2(
            p.row_major.data() + static_cast<std::size_t>(row) * kBlocks,
            p.activations.data(), kBlocks);
    }
    return out;
}

std::vector<float> run_ronin_avx2_fused_row_v3_table(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row) {
        out[row] = dot_q4k_q8k_avx2_row_v3_table(
            p.row_major.data() + static_cast<std::size_t>(row) * kBlocks,
            p.activations.data(), kBlocks);
    }
    return out;
}

std::vector<float> run_ronin_avx2_fused_row_v5_shuffle(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row) {
        out[row] = dot_q4k_q8k_avx2_row_v5_shuffle(
            p.row_major.data() + static_cast<std::size_t>(row) * kBlocks,
            p.activations.data(), kBlocks);
    }
    return out;
}

std::vector<float> run_ronin_avx2_fused_row_v6_f16c_broadcast(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row) {
        out[row] = dot_q4k_q8k_avx2_row_v6_f16c_broadcast(
            p.row_major.data() + static_cast<std::size_t>(row) * kBlocks,
            p.activations.data(), kBlocks);
    }
    return out;
}

std::vector<float> run_ronin_avx2_fused_row_v7_prepared(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row) {
        out[row] = dot_q4k_q8k_avx2_row_v7_prepared(
            p.prepared_row_major.data() + static_cast<std::size_t>(row) * kBlocks,
            p.activations.data(), kBlocks);
    }
    return out;
}

std::vector<float> run_ronin_avx2_fused_2row_shared_q8(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; row += 2) {
        dot_q4k_q8k_avx2_row_2way_shared_q8(
            p.row_major.data() + static_cast<std::size_t>(row) * kBlocks,
            p.row_major.data() + static_cast<std::size_t>(row + 1) * kBlocks,
            p.activations.data(), kBlocks, out.data() + row);
    }
    return out;
}

std::vector<float> run_ronin_vnni_fused_row_major(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row) {
        out[row] = dot_q4k_q8k_vnni_row(
            p.row_major.data() + static_cast<std::size_t>(row) * kBlocks,
            p.activations.data(), kBlocks);
    }
    return out;
}

std::vector<float> run_ronin_scalar(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row) {
        for (int b = 0; b < kBlocks; ++b) {
            out[row] += dot_q4k_q8k_scalar(
                p.row_major[static_cast<std::size_t>(row) * kBlocks + b],
                p.activations[b]);
        }
    }
    return out;
}

std::vector<float> run_ronin_block_major_individual(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int b = 0; b < kBlocks; ++b) {
        for (int row = 0; row < kRows; ++row) {
            out[row] += dot_q4k_q8k_avx2(
                p.block_major[static_cast<std::size_t>(b) * kRows + row],
                p.activations[b]);
        }
    }
    return out;
}

std::vector<float> run_ronin_block_major_shared4(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int b = 0; b < kBlocks; ++b) {
        for (int row = 0; row < kRows; row += 4) {
            float partial[4];
            dot_q4k_q8k_avx2_4row(
                p.block_major.data() + static_cast<std::size_t>(b) * kRows + row,
                p.activations[b], partial);
            for (int lane = 0; lane < 4; ++lane) out[row + lane] += partial[lane];
        }
    }
    return out;
}

bool same(const char* label, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        std::cerr << label << ": output size mismatch " << a.size() << " vs " << b.size() << '\n';
        return false;
    }
    double max_abs = 0.0;
    double max_rel = 0.0;
    std::size_t first_bad = a.size();
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(a[i]) - b[i]);
        const double scale = std::max(1.0, std::fabs(static_cast<double>(a[i])));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / scale);
        const double tolerance = 5e-3 * scale;
        if ((!std::isfinite(a[i]) || !std::isfinite(b[i]) || diff > tolerance) &&
            first_bad == a.size()) first_bad = i;
    }
    std::cerr << label << ": max_abs=" << max_abs << " max_rel=" << max_rel;
    if (first_bad != a.size()) {
        std::cerr << " first_bad_row=" << first_bad
                  << " ggml=" << a[first_bad] << " ronin=" << b[first_bad];
    }
    std::cerr << '\n';
    return first_bad == a.size();
}

template <typename Fn>
void measure(const char* name, double pack_ms, Fn fn) {
    (void)fn(); // warmup
    std::array<double, kRepetitions> samples{};
    double checksum = 0.0;
    for (int rep = 0; rep < kRepetitions; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        const auto out = fn();
        const auto stop = std::chrono::steady_clock::now();
        samples[rep] = std::chrono::duration<double, std::milli>(stop - start).count();
        checksum = std::accumulate(out.begin(), out.end(), 0.0);
    }
    std::sort(samples.begin(), samples.end());
    const double median_ms = samples[kRepetitions / 2];
    const double p90_ms = samples[(9 * kRepetitions + 9) / 10 - 1]; // nearest-rank p90
    const double output_blocks = static_cast<double>(kRows) * kBlocks;
    std::cout << name << ',' << std::fixed << std::setprecision(4) << pack_ms
              << ',' << median_ms << ',' << p90_ms
              << ',' << (median_ms * 1e6 / output_blocks)
              << ',' << (p90_ms * 1e6 / output_blocks)
              << ',' << std::setprecision(3) << checksum << '\n';
}
template <std::size_t N, typename Run>
void measure_interleaved_q4k(const std::array<const char*, N>& names,
                             double pack_ms, Run run_variant) {
    std::array<std::array<double, kRepetitions>, N> samples{};
    std::array<double, N> checksums{};
    // Three warmup rounds, also rotated, before collecting timed samples.
    for (int warmup = 0; warmup < 3; ++warmup) {
        for (int offset = 0; offset < static_cast<int>(N); ++offset) {
            const int variant = (warmup + offset) % static_cast<int>(N);
            (void) run_variant(variant);
        }
    }
    // Rotate execution order every repetition so one variant does not always
    // benefit from the same thermal/frequency position.
    for (int rep = 0; rep < kRepetitions; ++rep) {
        for (int offset = 0; offset < static_cast<int>(N); ++offset) {
            const int variant = (rep + offset) % static_cast<int>(N);
            const auto start = std::chrono::steady_clock::now();
            const auto output = run_variant(variant);
            const auto stop = std::chrono::steady_clock::now();
            samples[variant][rep] =
                std::chrono::duration<double, std::milli>(stop - start).count();
            checksums[variant] = std::accumulate(output.begin(), output.end(), 0.0);
        }
    }
    for (int variant = 0; variant < static_cast<int>(N); ++variant) {
        auto sorted = samples[variant];
        std::sort(sorted.begin(), sorted.end());
        const double median_ms = sorted[kRepetitions / 2];
        const double p90_ms = sorted[(9 * kRepetitions + 9) / 10 - 1];
        const double blocks = static_cast<double>(kRows) * kBlocks;
        std::cout << "interleaved_" << names[variant] << ','
                  << std::fixed << std::setprecision(4) << pack_ms << ','
                  << median_ms << ',' << p90_ms << ','
                  << (median_ms * 1e6 / blocks) << ','
                  << (p90_ms * 1e6 / blocks) << ','
                  << std::setprecision(3) << checksums[variant] << '\n';
    }
}

} // namespace

int main() {
#if !defined(RONIN_X86_TARGETS)
    std::cerr << "x86-only experiment\n";
    return 3;
#else
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        std::cerr << "AVX2/FMA unavailable; benchmark skipped\n";
        return 3;
    }
    const bool has_f16c = __builtin_cpu_supports("f16c");
    const char* vendor = detect_cpu_vendor();
    const bool prefer_v5 = has_f16c && std::strcmp(vendor, "AuthenticAMD") == 0;
    const bool has_vnni = __builtin_cpu_supports("avx512f") &&
                          __builtin_cpu_supports("avx512bw") &&
                          __builtin_cpu_supports("avx512vl") &&
                          __builtin_cpu_supports("avx512vnni") &&
                          __builtin_cpu_supports("fma");

    // Directly calling GGML's internal dot kernels bypasses backend setup.
    // Initialize CPU lookup tables (notably FP16 conversion tables) first.
    ggml_cpu_init();

    if (!check_fp16_table()) return 7;
    Projection p;
    fill_projection(p);
    const double prepared_scale_pack_ms = prepare_q4k_scales(p);
    const double pack_ms = pack_block_major(p);
    if (pack_ms < 0.0) return 4;

    const auto ggml = run_ggml_upstream(p);
    const auto ggml_generic = run_ggml_generic(p);
    const auto ronin_scalar = run_ronin_scalar(p);
    const auto ronin_row = run_ronin_row_major(p);
    const auto ronin_fused_row = run_ronin_avx2_fused_row_major(p);
    const auto ronin_fused_row_v2 = run_ronin_avx2_fused_row_v2(p);
    const auto ronin_fused_row_v3 = run_ronin_avx2_fused_row_v3_table(p);
    const auto ronin_fused_2row = run_ronin_avx2_fused_2row_shared_q8(p);
    std::vector<float> ronin_fused_row_v5;
    std::vector<float> ronin_fused_row_v6;
    std::vector<float> ronin_fused_row_v7;
    if (has_f16c) {
        ronin_fused_row_v5 = run_ronin_avx2_fused_row_v5_shuffle(p);
        ronin_fused_row_v6 = run_ronin_avx2_fused_row_v6_f16c_broadcast(p);
        ronin_fused_row_v7 = run_ronin_avx2_fused_row_v7_prepared(p);
    }
    std::vector<float> ronin_vnni;
    if (has_vnni) ronin_vnni = run_ronin_vnni_fused_row_major(p);
    const auto ronin_block = run_ronin_block_major_individual(p);
    const auto ronin_shared = run_ronin_block_major_shared4(p);
    const bool x86_ok = same("GGML x86 vs generic", ggml_generic, ggml);
    const bool scalar_ok = same("Ronin scalar vs GGML generic", ggml_generic, ronin_scalar);
    const bool row_ok = same("Ronin AVX2 block-dot row vs GGML generic", ggml_generic, ronin_row);
    const bool fused_row_ok = same("Ronin AVX2 fused full-row vs GGML generic", ggml_generic, ronin_fused_row);
    const bool fused_row_v2_ok = same("Ronin AVX2 vectorized-scale full-row vs GGML generic", ggml_generic, ronin_fused_row_v2);
    const bool fused_row_v3_ok = same("Ronin AVX2 FP16-table full-row vs GGML generic", ggml_generic, ronin_fused_row_v3);
    const bool fused_2row_ok = same("Ronin AVX2 full-K two-row shared-Q8 vs GGML generic", ggml_generic, ronin_fused_2row);
    const bool fused_row_v5_ok = !has_f16c || same("Ronin AVX2 F16C+scale-shuffle full-row vs GGML generic", ggml_generic, ronin_fused_row_v5);
    const bool fused_row_v6_ok = !has_f16c || same("Ronin AVX2 F16C+broadcast-scale full-row vs GGML generic", ggml_generic, ronin_fused_row_v6);
    const bool fused_row_v7_ok = !has_f16c || same("Ronin AVX2 pre-unpacked-scale full-row vs GGML generic", ggml_generic, ronin_fused_row_v7);
    const auto& ronin_vendor_selected = prefer_v5 ? ronin_fused_row_v5 : ronin_fused_row_v3;
    const bool vendor_selected_ok = same("Ronin AVX2 vendor-selected full-row vs GGML generic", ggml_generic, ronin_vendor_selected);
    const bool vnni_ok = !has_vnni || same("Ronin AVX-512 VNNI full-row vs GGML generic", ggml_generic, ronin_vnni);
    const bool block_ok = same("Ronin AVX2 block vs GGML generic", ggml_generic, ronin_block);
    const bool shared_ok = same("Ronin AVX2 shared4 vs GGML generic", ggml_generic, ronin_shared);
    if (!x86_ok || !scalar_ok || !row_ok || !fused_row_ok || !fused_row_v2_ok || !fused_row_v3_ok || !fused_2row_ok || !fused_row_v5_ok || !fused_row_v6_ok || !fused_row_v7_ok || !vendor_selected_ok || !vnni_ok || !block_ok || !shared_ok) {
        std::cerr << "upstream GGML / RoninCPU projection parity failed\n";
        return 2;
    }

    std::cout << "model=synthetic_Q4_K_Q8_K_projection,rows=" << kRows
              << ",K=" << kK << ",blocks_per_row=" << kBlocks
              << ",repetitions=" << kRepetitions << ",pack_ms=" << pack_ms
              << ",avx512_vnni=" << (has_vnni ? "yes" : "no")
              << ",prepared_scale_pack_ms=" << prepared_scale_pack_ms
              << ",original_weight_bytes=" << (p.row_major.size() * sizeof(BlockQ4K))
              << ",prepared_weight_bytes=" << (p.prepared_row_major.size() * sizeof(BlockQ4KPrepared)) << '\n';
    std::cout << "variant,pack_ms,median_ms,p90_ms,median_ns_per_output_block,p90_ns_per_output_block,checksum\n";
    measure("llama_cpp_pinned_ggml_generic", 0.0, [&] { return run_ggml_generic(p); });
    measure("llama_cpp_pinned_ggml_x86", 0.0, [&] { return run_ggml_upstream(p); });
    std::cout << "interleaved_variant,pack_ms,median_ms,p90_ms,median_ns_per_output_block,p90_ns_per_output_block,checksum\n";
    if (has_f16c) {
        measure_interleaved_q4k(
            std::array<const char*, 6>{"ggml_x86", "ronin_v3_fp16_table",
                "ronin_v5_scale_shuffle", "ronin_v6_f16c_broadcast",
                "ronin_v7_preunpacked_scale", "ronin_2row_shared_q8"}, 0.0,
            [&](int variant) -> std::vector<float> {
                if (variant == 0) return run_ggml_upstream(p);
                if (variant == 1) return run_ronin_avx2_fused_row_v3_table(p);
                if (variant == 2) return run_ronin_avx2_fused_row_v5_shuffle(p);
                if (variant == 3) return run_ronin_avx2_fused_row_v6_f16c_broadcast(p);
                if (variant == 4) return run_ronin_avx2_fused_row_v7_prepared(p);
                return run_ronin_avx2_fused_2row_shared_q8(p);
            });
    } else {
        measure_interleaved_q4k(
            std::array<const char*, 4>{"ggml_x86", "ronin_v3_fp16_table",
                "ronin_v5_scale_shuffle", "ronin_2row_shared_q8"}, 0.0,
            [&](int variant) -> std::vector<float> {
                if (variant == 0) return run_ggml_upstream(p);
                if (variant == 1) return run_ronin_avx2_fused_row_v3_table(p);
                if (variant == 2) return run_ronin_avx2_fused_row_v5_shuffle(p);
                return run_ronin_avx2_fused_2row_shared_q8(p);
            });
    }
    measure("ronincpu_avx2_row_major_block_dot", 0.0, [&] { return run_ronin_row_major(p); });
    measure("ronincpu_avx2_row_major_fused_full_row_v1", 0.0, [&] { return run_ronin_avx2_fused_row_major(p); });
    measure("ronincpu_avx2_row_major_fused_full_row_v2", 0.0, [&] { return run_ronin_avx2_fused_row_v2(p); });
    measure("ronincpu_avx2_row_major_fused_full_row_v3_fp16_table", 0.0, [&] { return run_ronin_avx2_fused_row_v3_table(p); });
    measure("ronincpu_avx2_row_major_fused_2row_full_k_shared_q8", 0.0, [&] { return run_ronin_avx2_fused_2row_shared_q8(p); });
    if (has_f16c) {
        measure("ronincpu_avx2_row_major_fused_full_row_v5_f16c_scale_shuffle", 0.0, [&] { return run_ronin_avx2_fused_row_v5_shuffle(p); });
        measure("ronincpu_avx2_row_major_fused_full_row_v6_f16c_broadcast", 0.0, [&] { return run_ronin_avx2_fused_row_v6_f16c_broadcast(p); });
        measure("ronincpu_avx2_row_major_fused_full_row_v7_preunpacked_scale", prepared_scale_pack_ms, [&] { return run_ronin_avx2_fused_row_v7_prepared(p); });
    }
    measure("ronincpu_avx2_vendor_selected_fused_full_row", 0.0, [&] {
        return prefer_v5 ? run_ronin_avx2_fused_row_v5_shuffle(p)
                         : run_ronin_avx2_fused_row_v3_table(p);
    });
    if (has_vnni)
        measure("ronincpu_avx512_vnni_row_major_fused_full_row", 0.0, [&] { return run_ronin_vnni_fused_row_major(p); });
    measure("ronincpu_avx2_block_major_individual", pack_ms, [&] { return run_ronin_block_major_individual(p); });
    measure("ronincpu_avx2_block_major_shared4", pack_ms, [&] { return run_ronin_block_major_shared4(p); });
    return 0;
#endif
}
