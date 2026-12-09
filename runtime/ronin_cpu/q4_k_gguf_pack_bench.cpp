#include "q4_k_gguf_layout.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <unistd.h>

namespace {
constexpr int kRows = 4096;
constexpr int kK = 4096;
constexpr int kBlocksPerRow = kK / 256;
constexpr int kRepetitions = 11;

struct Q4KBlockStorage {
    std::uint8_t bytes[144];
};
static_assert(sizeof(Q4KBlockStorage) == 144, "Q4_K block storage size");

void put_u32(std::ostream& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) out.put(static_cast<char>(value >> (8 * i)));
}
void put_u64(std::ostream& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) out.put(static_cast<char>(value >> (8 * i)));
}
void put_string(std::ostream& out, const std::string& value) {
    put_u64(out, value.size());
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
}

bool create_fixture(const std::filesystem::path& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write("GGUF", 4);
    put_u32(out, 3);
    put_u64(out, 1); // tensor count
    put_u64(out, 0); // metadata count
    put_string(out, "projection.weight");
    put_u32(out, 2);
    put_u64(out, kK);
    put_u64(out, kRows);
    put_u32(out, ronin::gguf::kGgmlTypeQ4K);
    put_u64(out, 0); // relative data offset
    while (static_cast<std::uint64_t>(out.tellp()) % 32 != 0) out.put('\0');

    Q4KBlockStorage block{};
    for (int row = 0; row < kRows; ++row) {
        for (int k_block = 0; k_block < kBlocksPerRow; ++k_block) {
            const auto marker = static_cast<std::uint8_t>(
                (row * kBlocksPerRow + k_block) & 0xff);
            std::fill(std::begin(block.bytes), std::end(block.bytes), marker);
            out.write(reinterpret_cast<const char*>(&block), sizeof(block));
        }
    }
    return static_cast<bool>(out);
}

std::uint64_t checksum(const std::vector<Q4KBlockStorage>& blocks) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto& block : blocks) {
        for (std::uint8_t byte : block.bytes) {
            hash ^= byte;
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

template <typename Samples>
void report_samples(Samples& samples) {
    std::sort(samples.begin(), samples.end());
}

int benchmark_real_model(const std::string& model_path, bool projection_only) {
    std::string error;
    const auto file = ronin::gguf::read_file(model_path, &error);
    if (!file) {
        std::cerr << "real GGUF parse failed: " << error << '\n';
        return 20;
    }
    ronin::gguf::MappedFile mapping;
    if (!mapping.open_readonly(model_path, &error)) {
        std::cerr << "real GGUF mmap failed: " << error << '\n';
        return 21;
    }

    const ronin::gguf::TensorInfo* selected = nullptr;
    std::uint64_t selected_bytes = 0;
    for (const auto& tensor : file->tensors) {
        if (tensor.ggml_type != ronin::gguf::kGgmlTypeQ4K ||
            tensor.dimensions.size() != 2) continue;
        if (projection_only &&
            (tensor.name.find("token_embd") != std::string::npos ||
             tensor.name.find("output") != std::string::npos)) continue;
        const auto bytes = ronin::gguf::tensor_storage_bytes(tensor, &error);
        if (!bytes) continue;
        const auto k = tensor.dimensions[0];
        const auto rows = tensor.dimensions[1];
        if (k == 0 || rows == 0 || k % 256 != 0 || rows % 4 != 0 ||
            k / 256 > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
            rows > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) continue;
        if (*bytes > selected_bytes) {
            selected = &tensor;
            selected_bytes = *bytes;
        }
    }
    if (!selected) {
        std::cerr << "real GGUF has no packable 2-D Q4_K tensor for requested selection" << '\n';
        return 22;
    }

    const auto view = ronin::gguf::map_tensor(*file, mapping, *selected, &error);
    if (!view) {
        std::cerr << "real GGUF TensorView failed: " << error << '\n';
        return 23;
    }
    const int k = static_cast<int>(selected->dimensions[0]);
    const int rows = static_cast<int>(selected->dimensions[1]);
    const int blocks = k / 256;
    const std::size_t count = static_cast<std::size_t>(rows) * blocks;

    std::vector<Q4KBlockStorage> warmup;
    if (!ronin::gguf::pack_q4k_tensor_view_block_major(*view, warmup, &error)) {
        std::cerr << "real GGUF direct pack failed: " << error << '\n';
        return 24;
    }
    warmup.clear();
    warmup.shrink_to_fit();


    constexpr std::array<int, 3> kTileSizes{{16, 64, 256}};
    std::array<double, kRepetitions> direct_samples{};
    std::array<std::array<double, kRepetitions>, kTileSizes.size()> tiled_samples{};
    std::array<std::uint64_t, kTileSizes.size()> tiled_hashes{};
    std::array<double, kRepetitions> materialize_samples{};
    std::uint64_t direct_hash = 0;
    std::uint64_t materialized_hash = 0;
    for (int rep = 0; rep < kRepetitions; ++rep) {
        std::vector<Q4KBlockStorage> packed;
        const auto start = std::chrono::steady_clock::now();
        if (!ronin::gguf::pack_q4k_tensor_view_block_major(*view, packed, &error)) {
            std::cerr << "timed real GGUF direct pack failed: " << error << '\n';
            return 25;
        }
        direct_samples[rep] = elapsed_ms(start);
        direct_hash = checksum(packed);
    }
    report_samples(direct_samples);
    struct rusage direct_usage {};
    getrusage(RUSAGE_SELF, &direct_usage);

    for (std::size_t tile = 0; tile < kTileSizes.size(); ++tile) {
        for (int rep = 0; rep < kRepetitions; ++rep) {
            std::vector<Q4KBlockStorage> packed;
            const auto start = std::chrono::steady_clock::now();
            if (!ronin::gguf::pack_q4k_tensor_view_block_major(
                    *view, packed, &error, kTileSizes[tile])) {
                std::cerr << "tiled real GGUF pack failed: " << error << '\n';
                return 28;
            }
            tiled_samples[tile][rep] = elapsed_ms(start);
            tiled_hashes[tile] = checksum(packed);
        }
        report_samples(tiled_samples[tile]);
        if (tiled_hashes[tile] != direct_hash) {
            std::cerr << "real GGUF tiled/direct checksum mismatch tile_rows="
                      << kTileSizes[tile] << '\n';
            return 29;
        }
    }
    struct rusage tiled_usage {};
    getrusage(RUSAGE_SELF, &tiled_usage);

    for (int rep = 0; rep < kRepetitions; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        std::vector<Q4KBlockStorage> row_major(count);
        std::memcpy(row_major.data(), view->data, static_cast<std::size_t>(view->bytes));
        std::vector<Q4KBlockStorage> packed;
        if (!pack_q4k_row_major_to_block_major(row_major, rows, blocks, packed)) {
            std::cerr << "real GGUF materialize + pack failed" << '\n';
            return 26;
        }
        materialize_samples[rep] = elapsed_ms(start);
        materialized_hash = checksum(packed);
    }
    report_samples(materialize_samples);
    if (direct_hash != materialized_hash) {
        std::cerr << "real GGUF direct/materialized checksums differ" << '\n';
        return 27;
    }
    struct rusage materialized_usage {};
    getrusage(RUSAGE_SELF, &materialized_usage);


    std::cout << "real_model_tensor,rows,K,source_bytes,direct_median_ms,direct_p90_ms,"
                 "tile16_median_ms,tile16_p90_ms,tile64_median_ms,tile64_p90_ms,"
                 "tile256_median_ms,tile256_p90_ms,materialize_plus_pack_median_ms,"
                 "materialize_plus_pack_p90_ms,extra_source_vector_bytes,max_scratch_bytes,"
                 "direct_peak_rss_kb,tiled_peak_rss_kb,materialize_peak_rss_kb,repetitions,checksum"
              << '\n';
    std::cout << '"' << selected->name << '"' << "," << rows << "," << k << ","
              << view->bytes << "," << std::fixed << std::setprecision(3)
              << direct_samples[5] << "," << direct_samples[9];
    for (std::size_t tile = 0; tile < kTileSizes.size(); ++tile)
        std::cout << "," << tiled_samples[tile][5] << "," << tiled_samples[tile][9];
    const std::uint64_t max_scratch_bytes =
        static_cast<std::uint64_t>(std::min(rows, kTileSizes.back())) *
        static_cast<std::uint64_t>(blocks) * sizeof(Q4KBlockStorage);
    std::cout << "," << materialize_samples[5] << "," << materialize_samples[9] << ","
              << view->bytes << "," << max_scratch_bytes << ","
              << direct_usage.ru_maxrss << "," << tiled_usage.ru_maxrss << ","
              << materialized_usage.ru_maxrss << "," << kRepetitions << ","
              << direct_hash << '\n';
    return 0;
}

std::string cpu_model_name() {
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        const auto separator = line.find(':');
        if (separator == std::string::npos) continue;
        if (line.substr(0, separator).find("model name") == std::string::npos)
            continue;
        const auto first = line.find_first_not_of(" \t", separator + 1);
        return first == std::string::npos ? "unknown" : line.substr(first);
    }
    return "unknown";
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 1) return benchmark_real_model(
        argv[1], argc > 2 && std::string(argv[2]) == "projection");
    const auto path = std::filesystem::temp_directory_path() /
        ("ronincpu-q4k-pack-" + std::to_string(static_cast<long long>(getpid())) + ".gguf");

    auto start = std::chrono::steady_clock::now();
    if (!create_fixture(path)) {
        std::cerr << "failed to create synthetic GGUF fixture\n";
        return 1;
    }
    const double fixture_write_ms = elapsed_ms(start);

    std::string error;
    start = std::chrono::steady_clock::now();
    const auto file = ronin::gguf::read_file(path.string(), &error);
    const double parse_ms = elapsed_ms(start);
    if (!file || file->tensors.size() != 1) {
        std::cerr << "GGUF parse failed: " << error << "\n";
        return 2;
    }

    ronin::gguf::MappedFile mapping;
    start = std::chrono::steady_clock::now();
    if (!mapping.open_readonly(path.string(), &error)) {
        std::cerr << "mmap failed: " << error << "\n";
        return 3;
    }
    const double mmap_open_ms = elapsed_ms(start);
    const auto view = ronin::gguf::map_tensor(*file, mapping, file->tensors[0], &error);
    if (!view) {
        std::cerr << "TensorView failed: " << error << "\n";
        return 4;
    }

    std::vector<Q4KBlockStorage> warmup;
    if (!ronin::gguf::pack_q4k_tensor_view_block_major(
            *view, warmup, &error)) {
        std::cerr << "warmup pack failed: " << error << "\n";
        return 5;
    }
    if (warmup.size() != static_cast<std::size_t>(kRows) * kBlocksPerRow) {
        std::cerr << "unexpected packed block count\n";
        return 6;
    }
    for (int block = 0; block < kBlocksPerRow; ++block) {
        for (int row = 0; row < kRows; ++row) {
            const auto expected = static_cast<std::uint8_t>(
                (row * kBlocksPerRow + block) & 0xff);
            if (warmup[static_cast<std::size_t>(block) * kRows + row].bytes[0] != expected) {
                std::cerr << "packed layout order mismatch\n";
                return 7;
            }
        }
    }

    warmup.clear();
    warmup.shrink_to_fit();

    std::array<double, kRepetitions> direct_samples{};
    std::array<double, kRepetitions> materialize_samples{};
    std::uint64_t final_checksum = 0;
    for (int rep = 0; rep < kRepetitions; ++rep) {
        std::vector<Q4KBlockStorage> packed;
        start = std::chrono::steady_clock::now();
        if (!ronin::gguf::pack_q4k_tensor_view_block_major(
                *view, packed, &error)) {
            std::cerr << "timed direct pack failed: " << error << "\\n";
            return 8;
        }
        direct_samples[rep] = elapsed_ms(start);
        final_checksum = checksum(packed);
    }
    std::sort(direct_samples.begin(), direct_samples.end());
    struct rusage direct_usage {};
    getrusage(RUSAGE_SELF, &direct_usage);

    std::uint64_t materialized_checksum = 0;
    for (int rep = 0; rep < kRepetitions; ++rep) {
        start = std::chrono::steady_clock::now();
        std::vector<Q4KBlockStorage> row_major(
            static_cast<std::size_t>(kRows) * kBlocksPerRow);
        std::memcpy(row_major.data(), view->data, static_cast<std::size_t>(view->bytes));
        std::vector<Q4KBlockStorage> packed;
        if (!pack_q4k_row_major_to_block_major(
                row_major, kRows, kBlocksPerRow, packed)) {
            std::cerr << "materialize + pack failed\\n";
            return 9;
        }
        materialize_samples[rep] = elapsed_ms(start);
        materialized_checksum = checksum(packed);
    }
    std::sort(materialize_samples.begin(), materialize_samples.end());
    if (final_checksum != materialized_checksum) {
        std::cerr << "direct and materialized pack checksums differ\\n";
        return 10;
    }

    struct rusage materialized_usage {};
    getrusage(RUSAGE_SELF, &materialized_usage);
    std::cout << "cpu,rows,K,source_bytes,packed_bytes,fixture_write_ms,parse_ms,mmap_open_ms,"
                 "direct_pack_median_ms,direct_pack_p90_ms,materialize_plus_pack_median_ms,"
                 "materialize_plus_pack_p90_ms,extra_source_vector_bytes,direct_peak_rss_kb,"
                 "materialize_peak_rss_kb,repetitions,checksum\n";
    std::cout << '"' << cpu_model_name() << '"' << "," << kRows << "," << kK << "," << view->bytes << ","
              << view->bytes << ","
              << std::fixed << std::setprecision(3) << fixture_write_ms << ","
              << parse_ms << "," << mmap_open_ms << ","
              << direct_samples[5] << "," << direct_samples[9] << ","
              << materialize_samples[5] << "," << materialize_samples[9] << ","
              << view->bytes << "," << direct_usage.ru_maxrss << ","
              << materialized_usage.ru_maxrss << "," << kRepetitions << ","
              << final_checksum << "\n";

    std::filesystem::remove(path);
    return 0;
}
