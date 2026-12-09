#define RONIN_Q4K_NO_MAIN
#include "q4_k_vnni.cpp"
#include "q4_k_layout.h"

#include <iomanip>
#include <string>
#include <vector>

namespace {
constexpr int kRows = 4096;
constexpr int kK = 4096;
constexpr int kBlocks = kK / 256;
constexpr int kMeasuredReps = 11;

struct Projection {
    std::vector<BlockQ4K> row_major;   // [output row][K block], GGUF-like
    std::vector<BlockQ4K> block_major; // [K block][output row], activation reuse
    std::array<BlockQ8K, kBlocks> activations{};
};

static void fill_projection(Projection& p) {
    std::mt19937 rng(20261209);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> activation_dist(-127, 127);
    p.row_major.resize(static_cast<std::size_t>(kRows) * kBlocks);
    for (auto& w : p.row_major) {
        w.d = 0x2c00;
        w.dmin = 0x2800;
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
}

static double pack_block_major(Projection& p) {
    const auto start = std::chrono::steady_clock::now();
    if (!pack_q4k_row_major_to_block_major(
            p.row_major, kRows, kBlocks, p.block_major)) return -1.0;
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

static std::vector<float> run_scalar_row_major(
    const Projection& p, const std::array<BlockQ8K, kBlocks>& activations) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row)
        for (int b = 0; b < kBlocks; ++b)
            out[row] += dot_q4k_q8k_scalar(
                p.row_major[static_cast<std::size_t>(row) * kBlocks + b],
                activations[b]);
    return out;
}

static std::vector<float> run_row_major_selected(
    const Projection& p, Q4KDotFn kernel) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row)
        for (int block = 0; block < kBlocks; ++block)
            out[row] += kernel(p.row_major[static_cast<std::size_t>(row) * kBlocks + block],
                               p.activations[block]);
    return out;
}

static std::vector<float> run_block_major_selected(
    const Projection& p, Q4KDotFn kernel) {
    std::vector<float> out(kRows, 0.0f);
    for (int block = 0; block < kBlocks; ++block)
        for (int row = 0; row < kRows; ++row)
            out[row] += kernel(p.block_major[static_cast<std::size_t>(block) * kRows + row],
                               p.activations[block]);
    return out;
}

template <Q4KDotFn Kernel>
static std::vector<float> run_row_major_direct(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row)
        for (int block = 0; block < kBlocks; ++block)
            out[row] += Kernel(p.row_major[static_cast<std::size_t>(row) * kBlocks + block],
                               p.activations[block]);
    return out;
}

template <Q4KDotFn Kernel>
static std::vector<float> run_block_major_direct(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int block = 0; block < kBlocks; ++block)
        for (int row = 0; row < kRows; ++row)
            out[row] += Kernel(p.block_major[static_cast<std::size_t>(block) * kRows + row],
                               p.activations[block]);
    return out;
}

// Resolve ISA/function-pointer dispatch once per projection rather than for every block.
static std::vector<float> run_row_major_hoisted(
    const Projection& p, Q4KDotFn kernel) {
#if defined(RONIN_X86_TARGETS)
    if (kernel == dot_q4k_q8k_vnni) return run_row_major_direct<dot_q4k_q8k_vnni>(p);
    if (kernel == dot_q4k_q8k_avx2) return run_row_major_direct<dot_q4k_q8k_avx2>(p);
#endif
    return run_row_major_direct<dot_q4k_q8k_scalar>(p);
}

static std::vector<float> run_block_major_hoisted(
    const Projection& p, Q4KDotFn kernel) {
#if defined(RONIN_X86_TARGETS)
    if (kernel == dot_q4k_q8k_vnni) return run_block_major_direct<dot_q4k_q8k_vnni>(p);
    if (kernel == dot_q4k_q8k_avx2) return run_block_major_direct<dot_q4k_q8k_avx2>(p);
#endif
    return run_block_major_direct<dot_q4k_q8k_scalar>(p);
}

static std::vector<float> run_row_major_avx2(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int row = 0; row < kRows; ++row)
        for (int b = 0; b < kBlocks; ++b)
            out[row] += dot_q4k_q8k_avx2(
                p.row_major[static_cast<std::size_t>(row) * kBlocks + b],
                p.activations[b]);
    return out;
}

static std::vector<float> run_block_major_individual(const Projection& p) {
    std::vector<float> out(kRows, 0.0f);
    for (int b = 0; b < kBlocks; ++b)
        for (int row = 0; row < kRows; ++row)
            out[row] += dot_q4k_q8k_avx2(
                p.block_major[static_cast<std::size_t>(b) * kRows + row],
                p.activations[b]);
    return out;
}

static std::vector<float> run_block_major_shared(
    const Projection& p, const std::array<BlockQ8K, kBlocks>& activations,
    int tile_rows, bool skip_exact_zero_blocks, Q4K4RowFn kernel) {
    std::vector<float> out(kRows, 0.0f);
    for (int b = 0; b < kBlocks; ++b) {
        // Exact skip only: Q8_K d==0 makes the complete block contribution zero.
        if (skip_exact_zero_blocks && activations[b].d == 0.0f) continue;
        for (int tile = 0; tile < kRows; tile += tile_rows) {
            const int tile_end = std::min(kRows, tile + tile_rows);
            for (int row = tile; row < tile_end; row += 4) {
                float partial[4];
                kernel(
                    p.block_major.data() + static_cast<std::size_t>(b) * kRows + row,
                    activations[b], partial);
                for (int lane = 0; lane < 4; ++lane) out[row + lane] += partial[lane];
            }
        }
    }
    return out;
}

template <Q4K4RowFn Kernel>
static std::vector<float> run_block_major_shared_direct(
    const Projection& p, const std::array<BlockQ8K, kBlocks>& activations,
    int tile_rows, bool skip_exact_zero_blocks) {
    std::vector<float> out(kRows, 0.0f);
    for (int b = 0; b < kBlocks; ++b) {
        if (skip_exact_zero_blocks && activations[b].d == 0.0f) continue;
        for (int tile = 0; tile < kRows; tile += tile_rows) {
            const int tile_end = std::min(kRows, tile + tile_rows);
            for (int row = tile; row < tile_end; row += 4) {
                float partial[4];
                Kernel(p.block_major.data() + static_cast<std::size_t>(b) * kRows + row,
                       activations[b], partial);
                for (int lane = 0; lane < 4; ++lane) out[row + lane] += partial[lane];
            }
        }
    }
    return out;
}

static std::vector<float> run_block_major_shared_hoisted(
    const Projection& p, const std::array<BlockQ8K, kBlocks>& activations,
    int tile_rows, bool skip_exact_zero_blocks, Q4K4RowFn kernel) {
#if defined(RONIN_X86_TARGETS)
    if (kernel == dot_q4k_q8k_vnni_4row)
        return run_block_major_shared_direct<dot_q4k_q8k_vnni_4row>(
            p, activations, tile_rows, skip_exact_zero_blocks);
    if (kernel == dot_q4k_q8k_avx2_4row)
        return run_block_major_shared_direct<dot_q4k_q8k_avx2_4row>(
            p, activations, tile_rows, skip_exact_zero_blocks);
#endif
    return run_block_major_shared_direct<dot_q4k_q8k_scalar_4row>(
        p, activations, tile_rows, skip_exact_zero_blocks);
}

static std::vector<float> run_block_major_shared_vnni(
    const Projection& p, int tile_rows, bool skip_exact_zero_blocks) {
    std::vector<float> out(kRows, 0.0f);
    for (int b = 0; b < kBlocks; ++b) {
        if (skip_exact_zero_blocks && p.activations[b].d == 0.0f) continue;
        for (int tile = 0; tile < kRows; tile += tile_rows) {
            const int tile_end = std::min(kRows, tile + tile_rows);
            for (int row = tile; row < tile_end; row += 4) {
                float partial[4];
                dot_q4k_q8k_vnni_4row(
                    p.block_major.data() + static_cast<std::size_t>(b) * kRows + row,
                    p.activations[b], partial);
                for (int lane = 0; lane < 4; ++lane) out[row + lane] += partial[lane];
            }
        }
    }
    return out;
}

static bool same(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float tol = 2e-3f * std::max(1.0f, std::fabs(a[i]));
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
            std::fabs(a[i] - b[i]) > tol) return false;
    }
    return true;
}

template <typename Fn>
static void measure(const char* name, int tile_rows, double pack_ms, Fn fn) {
    (void) fn();
    std::array<double, kMeasuredReps> samples{};
    double checksum = 0.0;
    for (int rep = 0; rep < kMeasuredReps; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        const auto output = fn();
        const auto stop = std::chrono::steady_clock::now();
        for (float v : output) checksum += v;
        samples[rep] = std::chrono::duration<double, std::nano>(stop - start).count() /
                       (static_cast<double>(kRows) * kBlocks);
    }
    std::sort(samples.begin(), samples.end());
    std::cout << name << "," << tile_rows << "," << std::fixed << std::setprecision(3)
              << pack_ms << "," << samples[5] << "," << samples[9] << ","
              << checksum << "\n";
}
} // namespace

int main() {
    const CpuFeatures features = detect_cpu_features();
    std::cout << "cpu_dispatch,selected=" << selected_q4k_backend(features) << "\n";
    if (!features.avx2) {
        std::cerr << "4096x4096 projection benchmark requires AVX2; scalar remains available.\n";
        return 3;
    }

    Projection p;
    fill_projection(p);
    const double pack_ms = pack_block_major(p);
    if (pack_ms < 0.0) {
        std::cerr << "invalid Q4_K layout conversion dimensions\n";
        return 4;
    }
    const auto scalar = run_scalar_row_major(p, p.activations);
    const Q4KDotFn selected_kernel = select_q4k_dot(features);
    const Q4K4RowFn selected_four_row_kernel = select_q4k_4row(features);
    std::cout << "four_row_dispatch,selected="
              << selected_q4k_4row_backend(features) << "\\n";
    const auto row_major_selected = run_row_major_selected(p, selected_kernel);
    const auto block_major_selected = run_block_major_selected(p, selected_kernel);
    const auto row_major_hoisted = run_row_major_hoisted(p, selected_kernel);
    const auto block_major_hoisted = run_block_major_hoisted(p, selected_kernel);
    const auto row_major = run_row_major_avx2(p);
    const auto block_individual = run_block_major_individual(p);
    if (!same(scalar, row_major_selected) || !same(scalar, block_major_selected) ||
        !same(scalar, row_major_hoisted) || !same(scalar, block_major_hoisted) ||
        !same(scalar, row_major) || !same(scalar, block_individual)) {
        std::cerr << "projection scalar/AVX2 layout parity failure\n";
        return 2;
    }
    for (int tile : {64, 128, 256, 512, 1024, 4096}) {
        if (!same(scalar, run_block_major_shared(p, p.activations, tile, false, selected_four_row_kernel))) {
            std::cerr << "projection shared/tiled parity failure tile_rows=" << tile << "\n";
            return 2;
        }
        if (features.avx512_vnni &&
            !same(scalar, run_block_major_shared_vnni(p, tile, false))) {
            std::cerr << "projection VNNI shared/tiled parity failure tile_rows="
                      << tile << "\n";
            return 6;
        }
    }

    const std::size_t matrix_bytes = p.row_major.size() * sizeof(BlockQ4K);
    std::cout << "shape,rows,K,blocks,matrix_bytes,temporary_pack_peak_bytes,repetitions\n";
    std::cout << "Q4K_projection," << kRows << "," << kK << "," << kBlocks << ","
              << matrix_bytes << "," << matrix_bytes * 2 << "," << kMeasuredReps << "\n";
    std::cout << "variant,tile_rows,pack_ms,median_ns_per_output_block,p90_ns_per_output_block,checksum\n";
    measure("row_major_selected_dispatch_indirect", kRows, 0.0,
            [&] { return run_row_major_selected(p, selected_kernel); });
    measure("row_major_selected_dispatch_hoisted", kRows, 0.0,
            [&] { return run_row_major_hoisted(p, selected_kernel); });
    measure("block_major_selected_dispatch_indirect", kRows, pack_ms,
            [&] { return run_block_major_selected(p, selected_kernel); });
    measure("block_major_selected_dispatch_hoisted", kRows, pack_ms,
            [&] { return run_block_major_hoisted(p, selected_kernel); });
    measure("row_major_avx2", kRows, 0.0, [&] { return run_row_major_avx2(p); });
    measure("block_major_individual_avx2", kRows, pack_ms,
            [&] { return run_block_major_individual(p); });
    for (int tile_rows = 64; tile_rows <= 4096; tile_rows *= 2) {
        measure("block_major_shared_4row_indirect_dispatch", tile_rows, pack_ms,
                [&] { return run_block_major_shared(p, p.activations, tile_rows, false, selected_four_row_kernel); });
        measure("block_major_shared_4row_hoisted_dispatch", tile_rows, pack_ms,
                [&] { return run_block_major_shared_hoisted(p, p.activations, tile_rows, false, selected_four_row_kernel); });
    }
    if (features.avx512_vnni) {
        for (int tile : {64, 128, 256, 512, 1024, 4096})
            measure("block_major_shared_vnni_4row", tile, pack_ms,
                    [&] { return run_block_major_shared_vnni(p, tile, false); });
    }
    // Sparse path is exact-only: d==0 is a mathematically zero Q8_K block.
    for (int zero_percent : {0, 25, 50}) {
        auto sparse_activations = p.activations;
        for (int b = 0; b < kBlocks; ++b) {
            const bool is_zero = zero_percent == 25 ? (b % 4 == 0) :
                                 zero_percent == 50 ? (b % 2 == 0) : false;
            if (!is_zero) continue;
            sparse_activations[b].d = 0.0f;
            sparse_activations[b].qs.fill(0);
            sparse_activations[b].bsums.fill(0);
        }
        const auto sparse_scalar = run_scalar_row_major(p, sparse_activations);
        const auto no_skip = run_block_major_shared(p, sparse_activations, 512, false, selected_four_row_kernel);
        const auto skip = run_block_major_shared(p, sparse_activations, 512, true, selected_four_row_kernel);
        if (!same(sparse_scalar, no_skip) || !same(sparse_scalar, skip)) {
            std::cerr << "exact-zero sparse skip parity failure sparsity="
                      << zero_percent << "%\n";
            return 5;
        }
        const std::string suffix = std::to_string(zero_percent) + "pct_zero";
        measure(("sparse_no_skip_" + suffix).c_str(), 512, pack_ms,
                [&] { return run_block_major_shared(p, sparse_activations, 512, false, selected_four_row_kernel); });
        measure(("sparse_exact_skip_" + suffix).c_str(), 512, pack_ms,
                [&] { return run_block_major_shared(p, sparse_activations, 512, true, selected_four_row_kernel); });
    }
    return 0;
}
