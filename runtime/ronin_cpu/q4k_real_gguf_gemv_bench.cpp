// Real GGUF Q4_K weight / Q8_K activation GEMV experiment.
// Uses real model weights, deterministic synthetic activations, and pinned GGML
// as the same-host reference. This is one projection layer, not full inference.
#define RONIN_Q4K_NO_MAIN
#include "q4_k_vnni.cpp"
#include "q4_k_gguf_layout.h"
#include "ggml-cpu/quants.h"
#include "ggml-quants.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <sys/resource.h>

namespace {
constexpr int kRepetitions = 21;
constexpr int kWarmups = 3;

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

bool check_outputs(const char* label, const std::vector<float>& reference,
                   const std::vector<float>& candidate) {
    if (reference.size() != candidate.size()) return false;
    double max_abs = 0.0;
    double max_rel = 0.0;
    std::size_t first_bad = reference.size();
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(reference[i]) - candidate[i]);
        const double scale = std::max(1.0, std::fabs(static_cast<double>(reference[i])));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / scale);
        if ((!std::isfinite(reference[i]) || !std::isfinite(candidate[i]) ||
             diff > 5e-3 * scale) && first_bad == reference.size()) first_bad = i;
    }
    std::cerr << label << ": max_abs=" << max_abs << " max_rel=" << max_rel;
    if (first_bad != reference.size())
        std::cerr << " first_bad_row=" << first_bad
                  << " reference=" << reference[first_bad]
                  << " candidate=" << candidate[first_bad];
    std::cerr << '\n';
    return first_bad == reference.size();
}

double checksum(const std::vector<float>& values) {
    double sum = 0.0;
    for (std::size_t i = 0; i < values.size(); ++i)
        sum += static_cast<double>(values[i]) * (1.0 + (i % 13) * 0.001);
    return sum;
}

std::vector<float> run_ggml(const block_q4_K* weights,
                            const std::vector<block_q8_K>& activations,
                            int rows, int k, bool generic) {
    const int blocks = k / 256;
    std::vector<float> output(rows, 0.0f);
    for (int row = 0; row < rows; ++row) {
        const auto* row_weights = weights + static_cast<std::size_t>(row) * blocks;
        if (generic) {
            ggml_vec_dot_q4_K_q8_K_generic(
                k, &output[row], sizeof(float), row_weights, sizeof(block_q4_K),
                activations.data(), sizeof(block_q8_K), 1);
        } else {
            ggml_vec_dot_q4_K_q8_K(
                k, &output[row], sizeof(float), row_weights, sizeof(block_q4_K),
                activations.data(), sizeof(block_q8_K), 1);
        }
    }
    return output;
}

// Block-major [K-block][output-row] GEMV. This indexing is part of the
// packer/kernel contract: four adjacent rows reuse each Q8_K activation block.
std::vector<float> run_ronin_v5(const std::vector<BlockQ4K>& weights,
                                const std::vector<BlockQ8K>& activations,
                                int rows, int blocks) {
    std::vector<float> output(rows, 0.0f);
    for (int block = 0; block < blocks; ++block) {
        const auto* block_rows = weights.data() + static_cast<std::size_t>(block) * rows;
        for (int row = 0; row < rows; row += 4) {
            float partial[4]{};
            dot_q4k_q8k_avx2_4row(block_rows + row, activations[block], partial);
            for (int lane = 0; lane < 4; ++lane) output[row + lane] += partial[lane];
        }
    }
    return output;
}

__attribute__((target("avx2")))
static void dot_q4k_q8k_avx2_4row_prepared(
    const BlockQ4KPrepared* weights, const BlockQ8K& activations,
    float* outputs) {
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m256i accum[4] = {
        _mm256_setzero_si256(), _mm256_setzero_si256(),
        _mm256_setzero_si256(), _mm256_setzero_si256()
    };
    std::int64_t sum_min[4] = {0, 0, 0, 0};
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
            const auto& w = weights[row];
            const std::uint8_t scale0 = w.scale_min[group0];
            const std::uint8_t min0 = w.scale_min[group0 + 8];
            const std::uint8_t scale1 = w.scale_min[group1];
            const std::uint8_t min1 = w.scale_min[group1 + 8];
            const __m256i packed = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w.qs.data() + pair * 32));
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
            sum_min[row] += static_cast<std::int64_t>(min0) * q8_sum0 +
                            static_cast<std::int64_t>(min1) * q8_sum1;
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

std::vector<float> run_ronin_v7(const std::vector<BlockQ4KPrepared>& weights,
                                const std::vector<BlockQ8K>& activations,
                                int rows, int blocks) {
    std::vector<float> output(rows, 0.0f);
    for (int block = 0; block < blocks; ++block) {
        const auto* block_rows = weights.data() + static_cast<std::size_t>(block) * rows;
        for (int row = 0; row < rows; row += 4) {
            float partial[4]{};
            dot_q4k_q8k_avx2_4row_prepared(
                block_rows + row, activations[block], partial);
            for (int lane = 0; lane < 4; ++lane) output[row + lane] += partial[lane];
        }
    }
    return output;
}

std::vector<float> run_ronin_v7_full_row(
    const std::vector<BlockQ4KPrepared>& row_major_weights,
    const std::vector<BlockQ8K>& activations, int rows, int blocks) {
    std::vector<float> output(rows, 0.0f);
    for (int row = 0; row < rows; ++row) {
        output[row] = dot_q4k_q8k_avx2_row_v7_prepared(
            row_major_weights.data() + static_cast<std::size_t>(row) * blocks,
            activations.data(), blocks);
    }
    return output;
}

template <typename Fn>
void measure_interleaved(const char* label, Fn&& fn,
                         std::array<double, kRepetitions>& samples,
                         double& final_checksum) {
    (void)fn();
    for (int rep = 0; rep < kRepetitions; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        const auto output = fn();
        samples[rep] = elapsed_ms(start);
        final_checksum = checksum(output);
    }
    std::sort(samples.begin(), samples.end());
    std::cout << label << ","
              << std::fixed << std::setprecision(4)
              << samples[kRepetitions / 2] << ","
              << samples[(9 * kRepetitions + 9) / 10 - 1] << ","
              << std::setprecision(6) << final_checksum << '\n';
}
} // namespace

int main(int argc, char** argv) {
#if !defined(RONIN_X86_TARGETS)
    std::cerr << "x86-only Q4_K real-GGUF experiment\n";
    return 3;
#else
    if (argc < 2) {
        std::cerr << "usage: q4k-real-gguf-gemv MODEL.gguf [tensor-name]\n";
        return 2;
    }
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c")) {
        std::cerr << "AVX2/FMA/F16C unavailable; v5/v7 comparison cannot run\n";
        return 3;
    }
    ggml_cpu_init();

    const std::string tensor_name =
        argc > 2 ? argv[2] : "blk.0.ffn_down.weight";
    std::string error;
    const auto file = ronin::gguf::read_file(argv[1], &error);
    if (!file) {
        std::cerr << "GGUF parse failed: " << error << '\n';
        return 10;
    }
    ronin::gguf::MappedFile mapping;
    if (!mapping.open_readonly(argv[1], &error)) {
        std::cerr << "GGUF mmap failed: " << error << '\n';
        return 11;
    }
    const ronin::gguf::TensorInfo* selected = nullptr;
    for (const auto& tensor : file->tensors)
        if (tensor.name == tensor_name) { selected = &tensor; break; }
    if (!selected) {
        std::cerr << "requested tensor not found: " << tensor_name << '\n';
        return 12;
    }
    if (selected->ggml_type != ronin::gguf::kGgmlTypeQ4K ||
        selected->dimensions.size() != 2) {
        std::cerr << "requested tensor is not a 2-D Q4_K tensor\n";
        return 13;
    }
    const auto view = ronin::gguf::map_tensor(*file, mapping, *selected, &error);
    if (!view) {
        std::cerr << "GGUF TensorView failed: " << error << '\n';
        return 14;
    }
    const std::uint64_t k64 = selected->dimensions[0];
    const std::uint64_t rows64 = selected->dimensions[1];
    if (k64 == 0 || rows64 == 0 || k64 % 256 != 0 || rows64 % 4 != 0 ||
        k64 / 256 > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
        rows64 > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        std::cerr << "tensor dimensions are not supported by this GEMV harness\n";
        return 15;
    }
    const int k = static_cast<int>(k64);
    const int rows = static_cast<int>(rows64);
    const int blocks = k / 256;
    const std::size_t count = static_cast<std::size_t>(rows) * blocks;
    if (view->bytes != count * sizeof(BlockQ4K)) {
        std::cerr << "tensor payload size mismatch\n";
        return 16;
    }

    static_assert(sizeof(BlockQ4K) == sizeof(block_q4_K),
                  "Ronin and GGML Q4_K block layouts must match");
    const auto* ggml_weights =
        reinterpret_cast<const block_q4_K*>(view->data);

    // Directly transpose from the read-only mmap TensorView into the kernel's
    // block-major layout. Do not materialize an intermediate row-major copy.
    std::vector<BlockQ4K> weights;
    std::array<double, kRepetitions> pack_samples{};
    double first_pack_ms = 0.0;
    for (int rep = 0; rep < kRepetitions; ++rep) {
        std::vector<BlockQ4K> packed;
        const auto pack_start = std::chrono::steady_clock::now();
        if (!ronin::gguf::pack_q4k_tensor_view_block_major(
                *view, packed, &error)) {
            std::cerr << "direct mmap Q4_K pack failed: " << error << '\n';
            return 16;
        }
        pack_samples[rep] = elapsed_ms(pack_start);
        if (rep == 0) {
            first_pack_ms = pack_samples[rep];
            weights = std::move(packed);
        }
    }
    std::sort(pack_samples.begin(), pack_samples.end());

    if (weights.size() != count) {
        std::cerr << "direct mmap pack returned unexpected block count\n";
        return 16;
    }
    std::vector<BlockQ4KPrepared> prepared(count);
    const auto cold_prepare_start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < count; ++i)
        prepare_q4k_block(weights[i], prepared[i]);
    const double scale_prepare_ms = elapsed_ms(cold_prepare_start);
    const double cold_pack_plus_scale_ms = first_pack_ms + scale_prepare_ms;

    // The full-row kernel expects [output-row][K-block], which is already
    // the canonical GGUF Q4_K payload order. Prepare directly from the
    // read-only mmap view: no block-major intermediate and no transpose.
    std::vector<BlockQ4KPrepared> row_major_prepared(count);
    const auto* row_major_source =
        reinterpret_cast<const BlockQ4K*>(ggml_weights);
    std::array<double, kRepetitions> row_major_prepare_samples{};
    const auto row_major_prepare_start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < count; ++i)
        prepare_q4k_block(row_major_source[i], row_major_prepared[i]);
    const double row_major_prepare_first_ms = elapsed_ms(row_major_prepare_start);
    for (int rep = 0; rep < kRepetitions; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < count; ++i)
            prepare_q4k_block(row_major_source[i], row_major_prepared[i]);
        row_major_prepare_samples[rep] = elapsed_ms(start);
    }
    std::sort(row_major_prepare_samples.begin(), row_major_prepare_samples.end());

    std::array<double, kRepetitions> scale_prepare_samples{};
    for (int rep = 0; rep < kRepetitions; ++rep) {
        const auto scale_start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < count; ++i)
            prepare_q4k_block(weights[i], prepared[i]);
        scale_prepare_samples[rep] = elapsed_ms(scale_start);
    }
    std::sort(scale_prepare_samples.begin(), scale_prepare_samples.end());

    std::mt19937 rng(0x51A7E2026);
    std::uniform_real_distribution<float> activation_dist(-1.0f, 1.0f);
    std::vector<float> activation_values(static_cast<std::size_t>(k));
    for (auto& value : activation_values) value = activation_dist(rng);
    std::vector<block_q8_K> ggml_activations(blocks);
    quantize_row_q8_K(activation_values.data(), ggml_activations.data(), k);
    std::vector<BlockQ8K> activations(blocks);
    std::memcpy(activations.data(), ggml_activations.data(),
                activations.size() * sizeof(BlockQ8K));

    const auto generic = run_ggml(ggml_weights, ggml_activations, rows, k, true);
    const auto upstream = run_ggml(ggml_weights, ggml_activations, rows, k, false);
    const auto ronin_v5 = run_ronin_v5(weights, activations, rows, blocks);
    const auto ronin_v7 = run_ronin_v7(prepared, activations, rows, blocks);
    const auto ronin_v7_full_row =
        run_ronin_v7_full_row(row_major_prepared, activations, rows, blocks);
    if (!check_outputs("GGML x86 vs GGML generic", generic, upstream) ||
        !check_outputs("Ronin v5 vs GGML generic", generic, ronin_v5) ||
        !check_outputs("Ronin v7 prepared vs GGML generic", generic, ronin_v7) ||
        !check_outputs("Ronin v7 full-row prepared vs GGML generic",
                       generic, ronin_v7_full_row)) {
        std::cerr << "real GGUF GEMV parity failed\n";
        return 17;
    }

    for (int warmup = 0; warmup < kWarmups; ++warmup) {
        (void)run_ggml(ggml_weights, ggml_activations, rows, k, false);
        (void)run_ronin_v5(weights, activations, rows, blocks);
        (void)run_ronin_v7(prepared, activations, rows, blocks);
        (void)run_ronin_v7_full_row(row_major_prepared, activations, rows, blocks);
    }
    std::array<double, kRepetitions> ggml_samples{}, v5_samples{}, v7_samples{}, v7_full_row_samples{};
    double ggml_sum = 0.0, v5_sum = 0.0, v7_sum = 0.0, v7_full_row_sum = 0.0;
    // Rotate order to reduce thermal/frequency-order bias.
    for (int rep = 0; rep < kRepetitions; ++rep) {
        for (int offset = 0; offset < 4; ++offset) {
            const int variant = (rep + offset) % 4;
            const auto start = std::chrono::steady_clock::now();
            std::vector<float> output;
            if (variant == 0) output = run_ggml(ggml_weights, ggml_activations, rows, k, false);
            else if (variant == 1) output = run_ronin_v5(weights, activations, rows, blocks);
            else if (variant == 2) output = run_ronin_v7(prepared, activations, rows, blocks);
            else output = run_ronin_v7_full_row(row_major_prepared, activations, rows, blocks);
            const double ms = elapsed_ms(start);
            if (variant == 0) { ggml_samples[rep] = ms; ggml_sum = checksum(output); }
            if (variant == 1) { v5_samples[rep] = ms; v5_sum = checksum(output); }
            if (variant == 2) { v7_samples[rep] = ms; v7_sum = checksum(output); }
            if (variant == 3) { v7_full_row_samples[rep] = ms; v7_full_row_sum = checksum(output); }
        }
    }
    std::sort(ggml_samples.begin(), ggml_samples.end());
    std::sort(v5_samples.begin(), v5_samples.end());
    std::sort(v7_samples.begin(), v7_samples.end());
    std::sort(v7_full_row_samples.begin(), v7_full_row_samples.end());
    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);

    std::cout << "tensor,rows,K,blocks_per_row,source_bytes,packed_bytes,prepared_bytes,"
                 "direct_mmap_pack_first_ms,direct_mmap_pack_median_ms,direct_mmap_pack_p90_ms,"
                 "scale_prepare_first_ms,scale_prepare_median_ms,cold_pack_plus_scale_ms,"
                 "row_major_mmap_prepare_first_ms,row_major_mmap_prepare_median_ms,"
                 "row_major_mmap_prepare_p90_ms,row_major_prepared_bytes,peak_rss_kb,repetitions\n";
    std::cout << '"' << tensor_name << '"' << ',' << rows << ',' << k << ','
              << blocks << ',' << view->bytes << ','
              << weights.size() * sizeof(BlockQ4K) << ','
              << prepared.size() * sizeof(BlockQ4KPrepared) << ','
              << std::fixed << std::setprecision(4)
              << first_pack_ms << ','
              << pack_samples[kRepetitions / 2] << ','
              << pack_samples[(9 * kRepetitions + 9) / 10 - 1] << ','
              << scale_prepare_ms << ','
              << scale_prepare_samples[kRepetitions / 2] << ','
              << cold_pack_plus_scale_ms << ',' << row_major_prepare_first_ms << ','
              << row_major_prepare_samples[kRepetitions / 2] << ','
              << row_major_prepare_samples[(9 * kRepetitions + 9) / 10 - 1] << ','
              << row_major_prepared.size() * sizeof(BlockQ4KPrepared) << ','
              << usage.ru_maxrss << ','
              << kRepetitions << '\n';
    std::cout << "variant,median_ms,p90_ms,weighted_checksum\n";
    auto report = [](const char* name, const auto& samples, double sum) {
        std::cout << name << ',' << std::fixed << std::setprecision(4)
                  << samples[kRepetitions / 2] << ','
                  << samples[(9 * kRepetitions + 9) / 10 - 1] << ','
                  << std::setprecision(6) << sum << '\n';
    };
    report("ggml_pinned_x86", ggml_samples, ggml_sum);
    report("ronin_v5_f16c_shuffle", v5_samples, v5_sum);
    report("ronin_v7_prepared_scale_block_major", v7_samples, v7_sum);
    report("ronin_v7_prepared_scale_full_row", v7_full_row_samples, v7_full_row_sum);
    return 0;
#endif
}
