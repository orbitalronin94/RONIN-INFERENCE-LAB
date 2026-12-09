// Independent Q4_K x Q8_K arithmetic oracle adapted from
// ggml-org/llama.cpp, ggml/src/ggml-cpu/quants.c:
// ggml_vec_dot_q4_K_q8_K_generic (MIT). Keep this deliberately separate
// from RoninCPU's get_scale_min_k4 helper so bit-layout bugs are detectable.
#define main ronin_embedded_microbench_main
#include "q4_k_vnni.cpp"
#undef main
#include "q4_k_layout.h"
#include "q4_k_gguf_layout.h"

#include <cstring>
#include <limits>

static float ggml_reference_one(const BlockQ4K& x, const BlockQ8K& y) {
    constexpr std::uint32_t kmask1 = 0x3f3f3f3f;
    constexpr std::uint32_t kmask2 = 0x0f0f0f0f;
    constexpr std::uint32_t kmask3 = 0x03030303;
    std::uint32_t utmp[4] = {};
    std::memcpy(utmp, x.scales.data(), 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const std::uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    const auto* scales = reinterpret_cast<const std::uint8_t*>(&utmp[0]);
    const auto* mins = reinterpret_cast<const std::uint8_t*>(&utmp[2]);

    std::array<std::uint8_t, 256> unpacked{};
    for (int chunk = 0; chunk < 4; ++chunk) {
        const auto* packed = x.qs.data() + chunk * 32;
        auto* dst = unpacked.data() + chunk * 64;
        for (int i = 0; i < 32; ++i) {
            dst[i] = packed[i] & 0x0f;
            dst[i + 32] = packed[i] >> 4;
        }
    }

    std::int64_t min_sum = 0;
    for (int i = 0; i < 16; ++i)
        min_sum += static_cast<std::int64_t>(y.bsums[i]) * mins[i / 2];

    std::int64_t scaled_sum = 0;
    for (int group = 0; group < 8; ++group) {
        std::int64_t dot = 0;
        for (int i = 0; i < 32; ++i)
            dot += static_cast<std::int64_t>(y.qs[group * 32 + i]) *
                   unpacked[group * 32 + i];
        scaled_sum += static_cast<std::int64_t>(scales[group]) * dot;
    }

    const float d = fp16_to_fp32(x.d) * y.d;
    const float dmin = fp16_to_fp32(x.dmin) * y.d;
    return d * static_cast<float>(scaled_sum) -
           dmin * static_cast<float>(min_sum);
}

int main() {
    // Verify the reusable layout transform and its inverse independently.
    std::vector<BlockQ4K> layout_source(12), layout_packed, layout_roundtrip;
    std::mt19937 layout_rng(0xB10C);
    for (auto& block : layout_source) {
        block.d = static_cast<std::uint16_t>(layout_rng());
        block.dmin = static_cast<std::uint16_t>(layout_rng());
        for (auto& v : block.scales) v = static_cast<std::uint8_t>(layout_rng());
        for (auto& v : block.qs) v = static_cast<std::uint8_t>(layout_rng());
    }
    if (!pack_q4k_row_major_to_block_major(layout_source, 4, 3, layout_packed) ||
        !unpack_q4k_block_major_to_row_major(layout_packed, 4, 3, layout_roundtrip) ||
        std::memcmp(layout_source.data(), layout_roundtrip.data(),
                    layout_source.size() * sizeof(BlockQ4K)) != 0 ||
        pack_q4k_row_major_to_block_major(layout_source, 5, 3, layout_packed)) {
        std::cerr << "Q4_K layout transform round-trip/shape validation failed\\n";
        return 7;
    }
    std::vector<std::uint8_t> mapped_payload(layout_source.size() * sizeof(BlockQ4K));
    std::memcpy(mapped_payload.data(), layout_source.data(), mapped_payload.size());
    std::vector<BlockQ4K> mapped_packed;
    if (!pack_q4k_bytes_to_block_major<BlockQ4K>(
            mapped_payload.data(), mapped_payload.size(), 4, 3, mapped_packed) ||
        std::memcmp(layout_packed.data(), mapped_packed.data(),
                    layout_packed.size() * sizeof(BlockQ4K)) != 0 ||
        pack_q4k_bytes_to_block_major<BlockQ4K>(
            mapped_payload.data(), mapped_payload.size() - 1, 4, 3, mapped_packed)) {
        std::cerr << "Q4_K mapped-payload packing/size validation failed\\n";
        return 9;
    }
    ronin::gguf::TensorView tensor_view;
    tensor_view.data = mapped_payload.data();
    tensor_view.bytes = mapped_payload.size();
    tensor_view.ggml_type = ronin::gguf::kGgmlTypeQ4K;
    tensor_view.dimensions = {768, 4};
    std::vector<BlockQ4K> tensor_packed;
    std::string tensor_error;
    if (!ronin::gguf::pack_q4k_tensor_view_block_major<BlockQ4K>(
            tensor_view, tensor_packed, &tensor_error) ||
        std::memcmp(layout_packed.data(), tensor_packed.data(),
                    layout_packed.size() * sizeof(BlockQ4K)) != 0) {
        std::cerr << "GGUF TensorView Q4_K pack failed: " << tensor_error << "\\n";
        return 10;
    }
    auto wrong_type_view = tensor_view;
    wrong_type_view.ggml_type = 0;
    if (ronin::gguf::pack_q4k_tensor_view_block_major<BlockQ4K>(
            wrong_type_view, tensor_packed, &tensor_error)) {
        std::cerr << "GGUF TensorView accepted non-Q4_K type\\n";
        return 11;
    }
    auto wrong_shape_view = tensor_view;
    wrong_shape_view.dimensions = {767, 4};
    if (ronin::gguf::pack_q4k_tensor_view_block_major<BlockQ4K>(
            wrong_shape_view, tensor_packed, &tensor_error)) {
        std::cerr << "GGUF TensorView accepted invalid Q4_K shape\\n";
        return 12;
    }

    // Exercise dispatch ordering without invoking unsupported instructions.
    if (select_q4k_dot(CpuFeatures{false, false}) != dot_q4k_q8k_scalar ||
        std::strcmp(selected_q4k_backend(CpuFeatures{false, false}), "scalar") != 0) {
        std::cerr << "scalar dispatch fallback selection failed\n";
        return 4;
    }
#if defined(RONIN_X86_TARGETS)
    if (select_q4k_dot(CpuFeatures{true, false}) != dot_q4k_q8k_avx2 ||
        std::strcmp(selected_q4k_backend(CpuFeatures{true, false}), "avx2") != 0) {
        std::cerr << "AVX2 dispatch selection failed\n";
        return 5;
    }
    // VNNI is a measured regression against upstream x86; keep AVX2 selected
    // even on VNNI-capable CPUs. The VNNI kernel remains correctness-tested below.
    if (select_q4k_dot(CpuFeatures{true, true}) != dot_q4k_q8k_avx2 ||
        std::strcmp(selected_q4k_backend(CpuFeatures{true, true}), "avx2") != 0) {
        std::cerr << "speed-only AVX2 dispatch selection failed\\n";
        return 6;
    }
#endif
    if (select_q4k_4row(CpuFeatures{false, false}) != dot_q4k_q8k_scalar_4row ||
        std::strcmp(selected_q4k_4row_backend(CpuFeatures{false, false}), "scalar4") != 0) {
        std::cerr << "scalar four-row fallback selection failed\\n";
        return 13;
    }
#if defined(RONIN_X86_TARGETS)
    if (select_q4k_4row(CpuFeatures{true, false}) != dot_q4k_q8k_avx2_4row ||
        select_q4k_4row(CpuFeatures{true, true}) != dot_q4k_q8k_avx2_4row) {
        std::cerr << "AVX2 shared-four-row dispatch selection failed\\n";
        return 15;
    }
#endif
    std::mt19937 rng(0x51A7E);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> activation_dist(-127, 127);
    std::uniform_int_distribution<int> half_dist(0x1800, 0x3c00);
    constexpr int cases = 10000;

    bool avx2 = false;
    bool vnni = false;
#if defined(RONIN_X86_TARGETS)
    __builtin_cpu_init();
    avx2 = __builtin_cpu_supports("avx2");
    const bool f16c = __builtin_cpu_supports("f16c");
    vnni = __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vnni");
#endif

    for (int c = 0; c < cases; ++c) {
        BlockQ4K q4{};
        BlockQ8K q8{};
        q4.d = static_cast<std::uint16_t>(half_dist(rng));
        q4.dmin = static_cast<std::uint16_t>(half_dist(rng));
        for (auto& v : q4.scales) v = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& v : q4.qs) v = static_cast<std::uint8_t>(byte_dist(rng));
        q8.d = std::uniform_real_distribution<float>(0.0001f, 0.25f)(rng);
        for (auto& v : q8.qs) v = static_cast<std::int8_t>(activation_dist(rng));

        // Deterministic format edges before the randomized population.
        if (c == 0) {
            q4.d = 0x0000; q4.dmin = 0x7bff;
            q4.scales.fill(0); q4.qs.fill(0);
            q8.qs.fill(-127);
        } else if (c == 1) {
            q4.d = 0x7bff; q4.dmin = 0x0001;
            q4.scales.fill(0xff); q4.qs.fill(0xff);
            for (int i = 0; i < 256; ++i) q8.qs[i] = (i & 1) ? 127 : -127;
        } else if (c == 2) {
            q4.d = 0x0001; q4.dmin = 0x0000;
            for (int i = 0; i < 12; ++i) q4.scales[i] = (i & 1) ? 0xff : 0x00;
            q8.qs.fill(127);
        } else if (c == 3) {
            q4.d = 0x7bff; q4.dmin = 0x7bff;
            q4.qs.fill(0x88);
            q8.qs.fill(-127);
        }
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += q8.qs[g * 16 + i];
            q8.bsums[g] = static_cast<std::int16_t>(sum);
        }

        const float ref = ggml_reference_one(q4, q8);
        const float scalar = dot_q4k_q8k_scalar(q4, q8);
        const float tolerance = 2e-5f * std::max(1.0f, std::fabs(ref));
        if (!std::isfinite(ref) || std::fabs(ref - scalar) > tolerance) {
            std::cerr << "GGML reference/scalar mismatch case=" << c
                      << " ref=" << ref << " scalar=" << scalar << "\n";
            return 1;
        }
#if defined(RONIN_X86_TARGETS)
        if (avx2) {
            const float got = dot_q4k_q8k_avx2(q4, q8);
            if (std::fabs(ref - got) > tolerance) {
                std::cerr << "GGML reference/AVX2 mismatch case=" << c << "\n";
                return 2;
            }
        }
        if (avx2 && f16c) {
            BlockQ4KPrepared prepared{};
            prepare_q4k_block(q4, prepared);
            const float got = dot_q4k_q8k_avx2_row_v7_prepared(&prepared, &q8, 1);
            const float v7_tolerance = 5e-3f * std::max(1.0f, std::fabs(ref));
            if (std::fabs(ref - got) > v7_tolerance) {
                std::cerr << "GGML reference/V7-prepared mismatch case=" << c
                          << " ref=" << ref << " got=" << got
                          << " d=0x" << std::hex << q4.d
                          << " dmin=0x" << q4.dmin << std::dec << "\\n";
                return 16;
            }
        }
        if (avx2 && f16c) {
            BlockQ4KScaleCache scale_cache{};
            prepare_q4k_scale_cache(q4, scale_cache);
            const float got = dot_q4k_q8k_avx2_row_v8_scalesidecar(
                &q4, &scale_cache, &q8, 1);
            const float v8_tolerance = 5e-3f * std::max(1.0f, std::fabs(ref));
            if (std::fabs(ref - got) > v8_tolerance) {
                std::cerr << "GGML reference/V8-scale-cache mismatch case=" << c
                          << " ref=" << ref << " got=" << got
                          << " d=0x" << std::hex << q4.d
                          << " dmin=0x" << q4.dmin << std::dec << "\\n";
                return 17;
            }
        }
        if (vnni) {
            const float got = dot_q4k_q8k_vnni(q4, q8);
            if (std::fabs(ref - got) > tolerance) {
                std::cerr << "GGML reference/VNNI mismatch case=" << c << "\\n";
                return 3;
            }
        }
        if (avx2 || vnni) {
            std::array<BlockQ4K, 4> weights{};
            std::array<float, 4> outputs{};
            std::array<float, 4> scalar_outputs{};
            for (int row = 0; row < 4; ++row) {
                weights[row] = q4;
                for (auto& value : weights[row].scales)
                    value = static_cast<std::uint8_t>(byte_dist(rng));
                for (auto& value : weights[row].qs)
                    value = static_cast<std::uint8_t>(byte_dist(rng));
            }
            const auto selected_four_row = select_q4k_4row(CpuFeatures{avx2, vnni});
            selected_four_row(weights.data(), q8, outputs.data());
            dot_q4k_q8k_scalar_4row(weights.data(), q8, scalar_outputs.data());
            for (int row = 0; row < 4; ++row) {
                const float row_ref = ggml_reference_one(weights[row], q8);
                const float row_tol = 2e-5f * std::max(1.0f, std::fabs(row_ref));
                if (!std::isfinite(row_ref) ||
                    std::fabs(row_ref - outputs[row]) > row_tol ||
                    std::fabs(row_ref - scalar_outputs[row]) > row_tol) {
                    std::cerr << "GGML reference/selected-4row mismatch case="
                              << c << " row=" << row << "\\n";
                    return 8;
                }
            }
            if (vnni) {
                dot_q4k_q8k_vnni_4row(weights.data(), q8, outputs.data());
                for (int row = 0; row < 4; ++row) {
                    const float row_ref = ggml_reference_one(weights[row], q8);
                    const float row_tol = 2e-5f * std::max(1.0f, std::fabs(row_ref));
                    if (!std::isfinite(row_ref) ||
                        std::fabs(row_ref - outputs[row]) > row_tol) {
                        std::cerr << "GGML reference/VNNI-4row mismatch case="
                                  << c << " row=" << row << "\\n";
                        return 14;
                    }
                }
            }
        }
#endif
    }

    std::cout << "GGML Q4_K x Q8_K independent reference parity: PASS ("
              << cases << " randomized blocks)\n";
    return 0;
}
