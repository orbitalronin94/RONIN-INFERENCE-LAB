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

static bool close_vectors(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float tolerance = 2e-3f * std::max(1.0f, std::fabs(a[i]));
        if (std::fabs(a[i] - b[i]) > tolerance) return false;
    }
    return true;
}

template <typename Fn>
static double measure_ns_per_output(Fn fn, int outputs, float& checksum) {
    (void) fn(); // warmup
    std::array<double, 3> samples{};
    checksum = 0.0f;
    for (int rep = 0; rep < 3; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = fn();
        const auto stop = std::chrono::steady_clock::now();
        samples[rep] = std::chrono::duration<double, std::nano>(stop - start).count() / outputs;
        for (float v : result) checksum += v;
    }
    std::sort(samples.begin(), samples.end());
    return samples[1];
}

int main() {
#if !defined(RONIN_X86_TARGETS)
    std::cerr << "This experiment currently requires x86 SIMD support.\n";
    return 3;
#else
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2")) {
        std::cerr << "AVX2 unavailable; scalar oracle only, benchmark skipped.\n";
        return 0;
    }

    // The hosted runner used for the first pass exposed a 260 MiB L3 cache.
    // Use a 512 MiB sequential working set so the dataset is larger than that
    // LLC; this is a streaming-like scan, not a cache-cold/random-access claim.
    const char* footprint_env = std::getenv("RONIN_DATASET_MIB");
    const std::size_t target_mib = footprint_env
        ? static_cast<std::size_t>(std::strtoull(footprint_env, nullptr, 10))
        : 512ULL;
    if (target_mib < 1 || target_mib > 4096) {
        std::cerr << "RONIN_DATASET_MIB must be between 1 and 4096.\\n";
        return 4;
    }
    const std::size_t target_footprint = target_mib * 1024ULL * 1024ULL;
    const int row_cases[] = {1, 4, 16, 64};
    const int k_cases[] = {262144, 1048576};
    std::mt19937 rng(20261209);
    volatile float sink = 0.0f;

    std::cout << "ronincpu_q4k_gemv,host_isa=avx2,cache_policy=sequential_large_working_set"
              << ",target_dataset_bytes=" << target_footprint
              << ",warmups=1,repetitions=3\n";

    for (int k : k_cases) {
        const int blocks = k / 256;
        for (int rows : row_cases) {
            const std::size_t bytes_per_bank =
                static_cast<std::size_t>(rows) * blocks * sizeof(BlockQ4K) +
                static_cast<std::size_t>(blocks) * sizeof(BlockQ8K);
            const int bank_count = std::max(1, static_cast<int>(
                (target_footprint + bytes_per_bank - 1) / bytes_per_bank));
            std::vector<Bank> banks(static_cast<std::size_t>(bank_count));
            for (auto& bank : banks) fill_bank(bank, rows, blocks, rng);

            const std::size_t dataset_bytes = bytes_per_bank * bank_count;
            const auto scalar = run_scalar(banks, rows, blocks);
            const auto individual_check = run_individual_avx2(banks, rows, blocks);
            if (!close_vectors(scalar, individual_check)) {
                std::cerr << "scalar/AVX2 parity failure rows=" << rows << " K=" << k << "\n";
                return 2;
            }

            float individual_checksum = 0.0f;
            const int output_blocks = rows * blocks * bank_count;
            const double individual_ns = measure_ns_per_output(
                [&] { return run_individual_avx2(banks, rows, blocks); },
                output_blocks, individual_checksum);

            std::cout << std::fixed << std::setprecision(3)
                      << "case,rows=" << rows << ",K=" << k
                      << ",blocks_per_row=" << blocks
                      << ",banks=" << bank_count
                      << ",dataset_MiB=" << (dataset_bytes / 1048576.0)
                      << ",individual_ns_per_output_block=" << individual_ns
                      << ",individual_checksum=" << individual_checksum;

            if (rows >= 4) {
                const auto shared_check = run_shared_avx2(banks, rows, blocks);
                if (!close_vectors(scalar, shared_check)) {
                    std::cerr << "scalar/shared-activation parity failure rows="
                              << rows << " K=" << k << "\n";
                    return 2;
                }
                float shared_checksum = 0.0f;
                const double shared_ns = measure_ns_per_output(
                    [&] { return run_shared_avx2(banks, rows, blocks); },
                    output_blocks, shared_checksum);
                const double speedup = individual_ns / shared_ns;
                std::cout << ",shared_activation_ns_per_output_block=" << shared_ns
                          << ",shared_checksum=" << shared_checksum
                          << ",shared_speedup=" << speedup;
                sink += shared_checksum;
            }
            std::cout << "\n";
            sink += individual_checksum;
        }
    }
    (void) sink;
    return 0;
#endif
}
