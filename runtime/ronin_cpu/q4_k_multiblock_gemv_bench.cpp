#define RONIN_Q4K_NO_MAIN
#include "q4_k_vnni.cpp"

#include <iomanip>
#include <vector>

struct Bank {
    std::vector<BlockQ4K> weights; // block-major: [block][output row]
    std::vector<BlockQ8K> activations;
};

static void fill_bank(Bank& bank, int rows, int blocks, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> activation_dist(-127, 127);
    bank.weights.resize(static_cast<std::size_t>(rows) * blocks);
    bank.activations.resize(blocks);
    for (auto& w : bank.weights) {
        w.d = 0x2c00;
        w.dmin = 0x2800;
        for (auto& v : w.scales) v = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& v : w.qs) v = static_cast<std::uint8_t>(byte_dist(rng));
    }
    for (auto& a : bank.activations) {
        a.d = 0.015625f;
        for (auto& v : a.qs) v = static_cast<std::int8_t>(activation_dist(rng));
        for (int group = 0; group < 16; ++group) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += a.qs[group * 16 + i];
            a.bsums[group] = static_cast<std::int16_t>(sum);
        }
    }
}

static std::vector<float> run_scalar(const std::vector<Bank>& banks, int rows, int blocks) {
    std::vector<float> out(rows, 0.0f);
    for (const auto& bank : banks) {
        for (int b = 0; b < blocks; ++b) {
            const auto& a = bank.activations[b];
            for (int r = 0; r < rows; ++r)
                out[r] += dot_q4k_q8k_scalar(bank.weights[b * rows + r], a);
        }
    }
    return out;
}

static std::vector<float> run_individual_avx2(const std::vector<Bank>& banks,
                                               int rows, int blocks) {
    std::vector<float> out(rows, 0.0f);
    for (const auto& bank : banks) {
        for (int b = 0; b < blocks; ++b) {
            const auto& a = bank.activations[b];
            for (int r = 0; r < rows; ++r)
                out[r] += dot_q4k_q8k_avx2(bank.weights[b * rows + r], a);
        }
    }
    return out;
}

static std::vector<float> run_shared_avx2(const std::vector<Bank>& banks,
                                           int rows, int blocks) {
    std::vector<float> out(rows, 0.0f);
    for (const auto& bank : banks) {
        for (int b = 0; b < blocks; ++b) {
            const auto& a = bank.activations[b];
            for (int r = 0; r < rows; r += 4) {
                float partial[4];
                dot_q4k_q8k_avx2_4row(bank.weights.data() + b * rows + r, a, partial);
                for (int lane = 0; lane < 4; ++lane) out[r + lane] += partial[lane];
            }
        }
    }
    return out;
}

static std::vector<float> run_shared_avx2_prefetch(const std::vector<Bank>& banks,
                                                    int rows, int blocks,
                                                    int distance_blocks) {
    std::vector<float> out(rows, 0.0f);
    for (const auto& bank : banks) {
        for (int b = 0; b < blocks; ++b) {
            const int future = b + distance_blocks;
            if (future < blocks) {
                __builtin_prefetch(bank.weights.data() + future * rows, 0, 1);
                __builtin_prefetch(bank.activations.data() + future, 0, 1);
            }
            const auto& a = bank.activations[b];
            for (int r = 0; r < rows; r += 4) {
                float partial[4];
                dot_q4k_q8k_avx2_4row(bank.weights.data() + b * rows + r, a, partial);
                for (int lane = 0; lane < 4; ++lane) out[r + lane] += partial[lane];
            }
        }
    }
    return out;
}

static bool close_vectors(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float tolerance = 2e-3f * std::max(1.0f, std::fabs(a[i]));
        if (std::fabs(a[i] - b[i]) > tolerance) return false;
    }
    return true;
}

template <typename Fn>
static double measure_ns_per_output(Fn fn, int outputs, float& checksum, int& passes_out) {
    constexpr int min_measured_output_blocks = 65536;
    passes_out = std::max(1, (min_measured_output_blocks + outputs - 1) / outputs);
    (void) fn(); // one warmup pass
    std::array<double, 3> samples{};
    checksum = 0.0f;
    for (int rep = 0; rep < 3; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        for (int pass = 0; pass < passes_out; ++pass) {
            const auto result = fn();
            for (float v : result) checksum += v;
        }
        const auto stop = std::chrono::steady_clock::now();
        samples[rep] = std::chrono::duration<double, std::nano>(stop - start).count() /
                       (static_cast<double>(outputs) * passes_out);
    }
    std::sort(samples.begin(), samples.end());
    return samples[1];
}

struct WorkingSet {
    const char* tier;
    std::size_t target_bytes;
    int k;
};

int main() {
#if !defined(RONIN_X86_TARGETS)
    std::cerr << "This experiment currently requires x86 SIMD support.\n";
    return 3;
#else
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2")) {
        std::cerr << "AVX2 unavailable; benchmark skipped.\n";
        return 3;
    }

    // K is chosen per tier so the per-bank minimum fits the target footprint.
    // 16 KiB fits per-core L1d on the observed hosts; 256 KiB fits private L2;
    // 8 MiB exceeds L2. 64 MiB may fit a large LLC or exceed a smaller one;
    // 512 MiB exceeds both observed LLC sizes. CPU/cache topology is captured.
    const WorkingSet working_sets[] = {
        {"L1_16K", 16ULL * 1024ULL, 256},
        {"L2_256K", 256ULL * 1024ULL, 4096},
        {"L2_LLC_8M", 8ULL * 1024ULL * 1024ULL, 65536},
        {"WORKING_SET_64M", 64ULL * 1024ULL * 1024ULL, 262144},
        {"WORKING_SET_512M", 512ULL * 1024ULL * 1024ULL, 1048576},
    };
    const int row_cases[] = {4, 16, 64};
    std::mt19937 rng(20261209);
    volatile float sink = 0.0f;

    std::cout << "tier,target_bytes,actual_dataset_bytes,rows,K,blocks_per_row,banks,passes,"
                 "individual_ns_per_output_block,shared_ns_per_output_block,"
                 "prefetch2_ns_per_output_block,prefetch8_ns_per_output_block,"
                 "prefetch32_ns_per_output_block,shared_speedup,individual_checksum,shared_checksum\n";

    for (const auto& ws : working_sets) {
        const int blocks = ws.k / 256;
        for (int rows : row_cases) {
            const std::size_t bytes_per_bank =
                static_cast<std::size_t>(rows) * blocks * sizeof(BlockQ4K) +
                static_cast<std::size_t>(blocks) * sizeof(BlockQ8K);
            const int bank_count = std::max(1, static_cast<int>(
                (ws.target_bytes + bytes_per_bank - 1) / bytes_per_bank));
            std::vector<Bank> banks(static_cast<std::size_t>(bank_count));
            for (auto& bank : banks) fill_bank(bank, rows, blocks, rng);

            const std::size_t dataset_bytes = bytes_per_bank * bank_count;
            const auto scalar = run_scalar(banks, rows, blocks);
            const auto individual_check = run_individual_avx2(banks, rows, blocks);
            if (!close_vectors(scalar, individual_check)) {
                std::cerr << "scalar/AVX2 parity failure tier=" << ws.tier
                          << " rows=" << rows << " K=" << ws.k << "\n";
                return 2;
            }
            const auto shared_check = run_shared_avx2(banks, rows, blocks);
            if (!close_vectors(scalar, shared_check)) {
                std::cerr << "scalar/shared parity failure tier=" << ws.tier
                          << " rows=" << rows << " K=" << ws.k << "\n";
                return 2;
            }
            for (int distance : {2, 8, 32}) {
                const auto prefetched = run_shared_avx2_prefetch(banks, rows, blocks, distance);
                if (!close_vectors(scalar, prefetched)) {
                    std::cerr << "scalar/prefetch parity failure tier=" << ws.tier
                              << " rows=" << rows << " distance=" << distance << "\n";
                    return 2;
                }
            }

            const int output_blocks = rows * blocks * bank_count;
            float individual_checksum = 0.0f;
            float shared_checksum = 0.0f;
            int individual_passes = 0;
            int shared_passes = 0;
            const double individual_ns = measure_ns_per_output(
                [&] { return run_individual_avx2(banks, rows, blocks); },
                output_blocks, individual_checksum, individual_passes);
            const double shared_ns = measure_ns_per_output(
                [&] { return run_shared_avx2(banks, rows, blocks); },
                output_blocks, shared_checksum, shared_passes);
            float prefetch2_checksum = 0.0f, prefetch8_checksum = 0.0f, prefetch32_checksum = 0.0f;
            int prefetch2_passes = 0, prefetch8_passes = 0, prefetch32_passes = 0;
            const double prefetch2_ns = measure_ns_per_output(
                [&] { return run_shared_avx2_prefetch(banks, rows, blocks, 2); },
                output_blocks, prefetch2_checksum, prefetch2_passes);
            const double prefetch8_ns = measure_ns_per_output(
                [&] { return run_shared_avx2_prefetch(banks, rows, blocks, 8); },
                output_blocks, prefetch8_checksum, prefetch8_passes);
            const double prefetch32_ns = measure_ns_per_output(
                [&] { return run_shared_avx2_prefetch(banks, rows, blocks, 32); },
                output_blocks, prefetch32_checksum, prefetch32_passes);
            if (individual_passes != shared_passes || individual_passes != prefetch2_passes ||
                individual_passes != prefetch8_passes || individual_passes != prefetch32_passes) {
                std::cerr << "internal measurement pass mismatch\n";
                return 4;
            }
            const double speedup = individual_ns / shared_ns;
            std::cout << ws.tier << "," << ws.target_bytes << "," << dataset_bytes
                      << "," << rows << "," << ws.k << "," << blocks << ","
                      << bank_count << "," << individual_passes << "," << std::fixed << std::setprecision(3)
                      << individual_ns << "," << shared_ns << ","
                      << prefetch2_ns << "," << prefetch8_ns << "," << prefetch32_ns << ","
                      << speedup << "," << individual_checksum << "," << shared_checksum << "\n";
            sink += individual_checksum + shared_checksum;
        }
    }
    (void) sink;
    return 0;
#endif
}
