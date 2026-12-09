// Compare the prepared-scale V7 AVX2 full-row kernel against the exact
// pinned upstream GGML Q4_K x Q8_K kernel on real Q4_K tensor bytes from GGUF.
// Activations are deterministic synthetic Q8_K blocks: this is a real-weight
// projection benchmark, not a full-model inference result.
#define RONIN_Q4K_NO_MAIN
#include "q4_k_vnni.cpp"
#include "q4_k_gguf_layout.h"
#include "ggml-cpu/quants.h"
#include "ggml-quants.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static_assert(sizeof(BlockQ4K) == sizeof(block_q4_K), "Q4_K block layout mismatch");
static_assert(sizeof(BlockQ4KPrepared) == 148, "prepared Q4_K block layout mismatch");
static_assert(sizeof(BlockQ8K) == sizeof(block_q8_K), "Q8_K block layout mismatch");
static_assert(offsetof(BlockQ4K, d) == offsetof(block_q4_K, d), "Q4_K d offset mismatch");
static_assert(offsetof(BlockQ4K, dmin) == offsetof(block_q4_K, dmin), "Q4_K dmin offset mismatch");
static_assert(offsetof(BlockQ4K, scales) == offsetof(block_q4_K, scales), "Q4_K scales offset mismatch");
static_assert(offsetof(BlockQ4K, qs) == offsetof(block_q4_K, qs), "Q4_K qs offset mismatch");
static_assert(offsetof(BlockQ8K, d) == offsetof(block_q8_K, d), "Q8_K d offset mismatch");
static_assert(offsetof(BlockQ8K, qs) == offsetof(block_q8_K, qs), "Q8_K qs offset mismatch");
static_assert(offsetof(BlockQ8K, bsums) == offsetof(block_q8_K, bsums), "Q8_K bsums offset mismatch");

namespace {
constexpr int kRepetitions = 21;
constexpr int kMaxTensors = 3;

struct TensorCandidate {
    const ronin::gguf::TensorInfo* info = nullptr;
    std::uint64_t bytes = 0;
};

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double position = (values.size() - 1) * p;
    const auto lo = static_cast<std::size_t>(position);
    const auto hi = std::min(lo + 1, values.size() - 1);
    return values[lo] + (values[hi] - values[lo]) * (position - lo);
}

void fill_activations(std::vector<BlockQ8K>& activations, std::uint64_t seed) {
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    std::uniform_int_distribution<int> qdist(-127, 127);
    for (auto& block : activations) {
        block.d = 0.015625f;
        for (auto& q : block.qs) q = static_cast<std::int8_t>(qdist(rng));
        for (int group = 0; group < 16; ++group) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += block.qs[group * 16 + i];
            block.bsums[group] = static_cast<std::int16_t>(sum);
        }
    }
}

void run_upstream(const BlockQ4K* weights, const BlockQ8K* activations,
                  int rows, int blocks, int k, std::vector<float>& output) {
    for (int row = 0; row < rows; ++row) {
        ggml_vec_dot_q4_K_q8_K(
            k, &output[row], sizeof(float),
            weights + static_cast<std::size_t>(row) * blocks, sizeof(block_q4_K),
            activations, sizeof(block_q8_K), 1);
    }
}

void run_scalar(const BlockQ4K* weights, const BlockQ8K* activations,
                 int rows, int blocks, std::vector<float>& output) {
    for (int row = 0; row < rows; ++row) {
        float sum = 0.0f;
        for (int block = 0; block < blocks; ++block) {
            sum += dot_q4k_q8k_scalar(
                weights[static_cast<std::size_t>(row) * blocks + block],
                activations[block]);
        }
        output[row] = sum;
    }
}

void run_generic(const BlockQ4K* weights, const BlockQ8K* activations,
                  int rows, int blocks, int k, std::vector<float>& output) {
    for (int row = 0; row < rows; ++row) {
        ggml_vec_dot_q4_K_q8_K_generic(
            k, &output[row], sizeof(float),
            weights + static_cast<std::size_t>(row) * blocks, sizeof(block_q4_K),
            activations, sizeof(block_q8_K), 1);
    }
}

void run_v7(const BlockQ4KPrepared* weights, const BlockQ8K* activations,
            int rows, int blocks, std::vector<float>& output) {
    for (int row = 0; row < rows; ++row) {
        output[row] = dot_q4k_q8k_avx2_row_v7_prepared(
            weights + static_cast<std::size_t>(row) * blocks, activations, blocks);
    }
}

void run_v8(const BlockQ4K* weights, const BlockQ4KScaleCache* scale_cache,
            const BlockQ8K* activations, int rows, int blocks,
            std::vector<float>& output) {
    for (int row = 0; row < rows; ++row) {
        output[row] = dot_q4k_q8k_avx2_row_v8_scalesidecar(
            weights + static_cast<std::size_t>(row) * blocks,
            scale_cache + static_cast<std::size_t>(row) * blocks,
            activations, blocks);
    }
}

bool compare_outputs(const std::vector<float>& upstream,
                     const std::vector<float>& candidate,
                     double& max_abs, double& max_rel,
                     double& rms_rel, double& p99_abs) {
    if (upstream.size() != candidate.size()) return false;
    max_abs = 0.0;
    max_rel = 0.0;
    double sum_sq_diff = 0.0;
    double sum_sq_ref = 0.0;
    std::vector<double> abs_errors;
    abs_errors.reserve(upstream.size());
    for (std::size_t i = 0; i < upstream.size(); ++i) {
        const double a = upstream[i];
        const double b = candidate[i];
        if (!std::isfinite(a) || !std::isfinite(b)) return false;
        const double diff = std::fabs(a - b);
        const double scale = std::max(1.0, std::fabs(a));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / scale);
        sum_sq_diff += diff * diff;
        sum_sq_ref += a * a;
        abs_errors.push_back(diff);
    }
    rms_rel = std::sqrt(sum_sq_diff / std::max(1e-30, sum_sq_ref));
    p99_abs = percentile(abs_errors, 0.99);
    return max_rel <= 5e-3;
}

double checksum(const std::vector<float>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0);
}

bool benchmark_tensor(const ronin::gguf::TensorView& view,
                      const ronin::gguf::TensorInfo& info,
                      std::uint64_t tensor_index) {
    if (info.dimensions.size() != 2) return false;
    const std::uint64_t k64 = info.dimensions[0];
    const std::uint64_t rows64 = info.dimensions[1];
    if (k64 == 0 || rows64 == 0 || k64 % 256 != 0 ||
        k64 > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
        rows64 > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) return false;
    const int k = static_cast<int>(k64);
    const int rows = static_cast<int>(rows64);
    const int blocks = k / 256;
    const std::size_t count = static_cast<std::size_t>(rows) * blocks;
    if (view.bytes != count * sizeof(BlockQ4K)) return false;

    const auto* original = reinterpret_cast<const BlockQ4K*>(view.data);
    std::vector<BlockQ4KPrepared> prepared(count);
    const auto prep_start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < count; ++i)
        prepare_q4k_block(original[i], prepared[i]);
    const double prepare_ms = elapsed_ms(prep_start);

    std::vector<BlockQ4KScaleCache> scale_cache(count);
    const auto scale_prep_start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < count; ++i)
        prepare_q4k_scale_cache(original[i], scale_cache[i]);
    const double scale_prepare_ms = elapsed_ms(scale_prep_start);

    std::vector<BlockQ8K> activations(static_cast<std::size_t>(blocks));
    fill_activations(activations, 20261209ULL + tensor_index);
    std::vector<float> upstream(static_cast<std::size_t>(rows), 0.0f);
    std::vector<float> generic(static_cast<std::size_t>(rows), 0.0f);
    std::vector<float> scalar(static_cast<std::size_t>(rows), 0.0f);
    std::vector<float> candidate(static_cast<std::size_t>(rows), 0.0f);
    std::vector<float> candidate_v8(static_cast<std::size_t>(rows), 0.0f);

    run_upstream(original, activations.data(), rows, blocks, k, upstream);
    run_generic(original, activations.data(), rows, blocks, k, generic);
    run_scalar(original, activations.data(), rows, blocks, scalar);
    run_v7(prepared.data(), activations.data(), rows, blocks, candidate);
    run_v8(original, scale_cache.data(), activations.data(), rows, blocks, candidate_v8);
    double max_abs = 0.0, max_rel = 0.0, rms_rel = 0.0, p99_abs = 0.0;
    if (!compare_outputs(upstream, generic, max_abs, max_rel, rms_rel, p99_abs)) {
        std::cerr << "upstream/generic mismatch tensor=" << info.name
                  << " max_abs=" << max_abs << " max_rel=" << max_rel
                  << " rms_rel=" << rms_rel << " p99_abs=" << p99_abs << "\n";
        return false;
    }
    if (!compare_outputs(generic, scalar, max_abs, max_rel, rms_rel, p99_abs)) {
        std::size_t first_bad = 0;
        for (; first_bad < generic.size(); ++first_bad) {
            const double diff = std::fabs(static_cast<double>(generic[first_bad]) - scalar[first_bad]);
            const double scale = std::max(1.0, std::fabs(static_cast<double>(generic[first_bad])));
            if (!std::isfinite(generic[first_bad]) || !std::isfinite(scalar[first_bad]) ||
                diff > 5e-3 * scale) break;
        }
        const auto& w = original[first_bad * static_cast<std::size_t>(blocks)];
        const auto& p = prepared[first_bad * static_cast<std::size_t>(blocks)];
        std::cerr << "generic/scalar mismatch tensor=" << info.name
                  << " rows=" << rows << " K=" << k << " blocks=" << blocks
                  << " row=" << first_bad
                  << " generic=" << generic[first_bad]
                  << " upstream=" << upstream[first_bad]
                  << " scalar=" << scalar[first_bad]
                  << " v7=" << candidate[first_bad]
                  << " max_abs=" << max_abs << " max_rel=" << max_rel
                  << " rms_rel=" << rms_rel << " p99_abs=" << p99_abs
                  << " d=0x" << std::hex << w.d << " dmin=0x" << w.dmin
                  << " q8d=" << std::dec << activations[0].d
                  << " q8bsums=";
        for (int i = 0; i < 16; ++i) std::cerr << activations[0].bsums[i] << ',';
        std::cerr << " scale_min=";
        for (auto v : p.scale_min) std::cerr << static_cast<int>(v) << ',';
        std::cerr << " qs=";
        for (int i = 0; i < 16; ++i) std::cerr << static_cast<int>(w.qs[i]) << ',';
        std::cerr << "\\n";
        return false;
    }
    if (!compare_outputs(generic, candidate, max_abs, max_rel, rms_rel, p99_abs)) {
        std::size_t first_bad = 0;
        for (; first_bad < generic.size(); ++first_bad) {
            const double diff = std::fabs(static_cast<double>(generic[first_bad]) - candidate[first_bad]);
            const double scale = std::max(1.0, std::fabs(static_cast<double>(generic[first_bad])));
            if (!std::isfinite(generic[first_bad]) || !std::isfinite(candidate[first_bad]) ||
                diff > 5e-3 * scale) break;
        }
        const auto& first_weight = original[first_bad * static_cast<std::size_t>(blocks)];
        const auto& first_prepared = prepared[first_bad * static_cast<std::size_t>(blocks)];
        std::cerr << "V7/generic parity failure tensor=" << info.name
                  << " row=" << first_bad
                  << " generic=" << generic[first_bad]
                  << " upstream=" << upstream[first_bad]
                  << " scalar=" << scalar[first_bad]
                  << " v7=" << candidate[first_bad]
                  << " max_abs=" << max_abs << " max_rel=" << max_rel
                  << " rms_rel=" << rms_rel << " p99_abs=" << p99_abs
                  << " d=0x" << std::hex << first_weight.d
                  << " dmin=0x" << first_weight.dmin
                  << " scale_min=";
        for (auto v : first_prepared.scale_min) std::cerr << static_cast<int>(v) << ',';
        std::cerr << std::dec << "\n";
        return false;
    }

    double v8_max_abs = 0.0, v8_max_rel = 0.0, v8_rms_rel = 0.0, v8_p99_abs = 0.0;
    if (!compare_outputs(generic, candidate_v8, v8_max_abs, v8_max_rel, v8_rms_rel, v8_p99_abs)) {
        std::cerr << "V8/generic parity failure tensor=" << info.name
                  << " max_abs=" << v8_max_abs << " max_rel=" << v8_max_rel
                  << " rms_rel=" << v8_rms_rel << " p99_abs=" << v8_p99_abs << "\\n";
        return false;
    }

    std::vector<double> upstream_samples, v7_samples, v8_samples;
    upstream_samples.reserve(kRepetitions);
    v7_samples.reserve(kRepetitions);
    v8_samples.reserve(kRepetitions);
    for (int rep = 0; rep < kRepetitions; ++rep) {
        const int first = rep % 3;
        for (int order = 0; order < 3; ++order) {
            const int variant = (first + order) % 3;
            const auto start = std::chrono::steady_clock::now();
            if (variant == 0)
                run_upstream(original, activations.data(), rows, blocks, k, upstream);
            else if (variant == 1)
                run_v7(prepared.data(), activations.data(), rows, blocks, candidate);
            else
                run_v8(original, scale_cache.data(), activations.data(), rows, blocks, candidate_v8);
            const double ms = elapsed_ms(start);
            if (variant == 0) upstream_samples.push_back(ms);
            else if (variant == 1) v7_samples.push_back(ms);
            else v8_samples.push_back(ms);
        }
    }

    const double up_med = percentile(upstream_samples, 0.5);
    const double v7_med = percentile(v7_samples, 0.5);
    const double v8_med = percentile(v8_samples, 0.5);
    const double up_p90 = percentile(upstream_samples, 0.9);
    const double v7_p90 = percentile(v7_samples, 0.9);
    const double v8_p90 = percentile(v8_samples, 0.9);
    const double v7_ratio = up_med / v7_med;
    const double v8_ratio = up_med / v8_med;
    const double full_sidecar_bytes = prepared.size() * sizeof(BlockQ4KPrepared);
    const double scale_sidecar_bytes = scale_cache.size() * sizeof(BlockQ4KScaleCache);
    const double full_sidecar_over_source = full_sidecar_bytes / static_cast<double>(view.bytes);
    const double scale_sidecar_over_source = scale_sidecar_bytes / static_cast<double>(view.bytes);
    const double v7_break_even = v7_ratio > 1.0
        ? prepare_ms / (up_med - v7_med) : 0.0;
    const double v8_break_even = v8_ratio > 1.0
        ? scale_prepare_ms / (up_med - v8_med) : 0.0;

    std::cout << '"' << info.name << '"' << ','
              << rows << ',' << k << ',' << blocks << ',' << view.bytes << ','
              << full_sidecar_bytes << ',' << full_sidecar_over_source << ','
              << scale_sidecar_bytes << ',' << scale_sidecar_over_source << ','
              << std::fixed << std::setprecision(6)
              << prepare_ms << ',' << scale_prepare_ms << ','
              << up_med << ',' << v7_med << ',' << v8_med << ','
              << v7_ratio << ',' << v8_ratio << ','
              << up_p90 << ',' << v7_p90 << ',' << v8_p90 << ','
              << max_abs << ',' << max_rel << ',' << rms_rel << ',' << p99_abs << ','
              << v8_max_abs << ',' << v8_max_rel << ',' << v8_rms_rel << ',' << v8_p99_abs << ','
              << checksum(upstream) << ',' << checksum(candidate) << ',' << checksum(candidate_v8) << ','
              << v7_break_even << ',' << v8_break_even << ',' << kRepetitions << "\\n";
    return true;
}
} // namespace

int main(int argc, char** argv) {
#if !defined(RONIN_X86_TARGETS)
    std::cerr << "V7 benchmark requires x86 AVX2/FMA/F16C.\n";
    return 77;
#else
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") ||
        !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c")) {
        std::cerr << "V7 benchmark requires AVX2/FMA/F16C.\n";
        return 77;
    }
    if (argc != 2) {
        std::cerr << "usage: q4k_real_tensor_compare MODEL.gguf\n";
        return 64;
    }

    // Upstream GGML Q4_K kernels use CPU FP16 lookup tables. Initialize them
    // exactly as llama.cpp does before calling either upstream dot function.
    ggml_cpu_init();

    std::string error;
    const std::string model_path = argv[1];
    const auto file = ronin::gguf::read_file(model_path, &error);
    if (!file) {
        std::cerr << "GGUF parse failed: " << error << "\n";
        return 20;
    }
    ronin::gguf::MappedFile mapping;
    if (!mapping.open_readonly(model_path, &error)) {
        std::cerr << "GGUF mmap failed: " << error << "\n";
        return 21;
    }

    std::vector<TensorCandidate> candidates;
    for (const auto& tensor : file->tensors) {
        if (tensor.ggml_type != ronin::gguf::kGgmlTypeQ4K ||
            tensor.dimensions.size() != 2) continue;
        if (tensor.name.find("token_embd") != std::string::npos ||
            tensor.name.find("output") != std::string::npos) continue;
        if (tensor.dimensions[0] % 256 != 0) continue;
        const auto bytes = ronin::gguf::tensor_storage_bytes(tensor, &error);
        if (!bytes) continue;
        candidates.push_back({&tensor, *bytes});
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const TensorCandidate& a, const TensorCandidate& b) {
                  return a.bytes > b.bytes;
              });
    if (candidates.empty()) {
        std::cerr << "no suitable 2-D Q4_K projection tensors found\n";
        return 22;
    }
    if (candidates.size() > kMaxTensors) candidates.resize(kMaxTensors);

    std::cout << "tensor,rows,K,blocks_per_row,source_bytes,full_sidecar_bytes,full_sidecar_over_source,"
                 "scale_sidecar_bytes,scale_sidecar_over_source,full_prepare_ms,scale_prepare_ms,"
                 "upstream_median_ms,v7_median_ms,v8_median_ms,v7_speedup,v8_speedup,"
                 "upstream_p90_ms,v7_p90_ms,v8_p90_ms,"
                 "v7_max_abs,v7_max_rel,v7_rms_rel,v7_p99_abs,"
                 "v8_max_abs,v8_max_rel,v8_rms_rel,v8_p99_abs,"
                 "upstream_checksum,v7_checksum,v8_checksum,v7_break_even,v8_break_even,repetitions\\n"
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto view = ronin::gguf::map_tensor(
            *file, mapping, *candidates[i].info, &error);
        if (!view) {
            std::cerr << "TensorView failed for " << candidates[i].info->name
                      << ": " << error << "\n";
            return 23;
        }
        if (!benchmark_tensor(*view, *candidates[i].info, i)) return 24;
    }
    return 0;
#endif
}
