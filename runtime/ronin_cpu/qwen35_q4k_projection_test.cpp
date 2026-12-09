#include "qwen35_q4k_projection.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
    constexpr std::size_t k = 512;
    constexpr std::size_t rows = 8;
    constexpr std::size_t blocks_per_row = k / 256;
    std::mt19937 rng(0xC0FFEEu);
    std::uniform_real_distribution<float> input_dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> nibble_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(0, 63);

    std::vector<std::uint8_t> payload(rows * blocks_per_row * 144);
    for (std::size_t block = 0; block < rows * blocks_per_row; ++block) {
        auto* p = payload.data() + block * 144;
        // Finite positive fp16 d and dmin (0x3c00 == 1.0).
        p[0] = 0x00; p[1] = 0x3c;
        p[2] = 0x00; p[3] = 0x3c;
        for (int i = 0; i < 12; ++i)
            p[4 + i] = static_cast<std::uint8_t>(scale_dist(rng));
        for (int i = 0; i < 128; ++i)
            p[16 + i] = static_cast<std::uint8_t>(nibble_dist(rng));
    }
    std::vector<float> input(k), output(rows), reference(rows);
    for (float& value : input) value = input_dist(rng);

    ronin::gguf::TensorView view;
    view.data = payload.data();
    view.bytes = payload.size();
    view.ggml_type = 12;
    view.dimensions = {k, rows};
    std::string error;
    if (!ronin::qwen35::q4k_gemv_f32(view, input.data(), output.data(), false, &error) ||
        !ronin::qwen35::q4k_gemv_f32(view, input.data(), reference.data(), true, &error)) {
        std::cerr << "Q4_K GEMV failed: " << error << '\n';
        return 1;
    }
    for (std::size_t i = 0; i < output.size(); ++i) {
        const float value = output[i];
        if (!std::isfinite(value)) {
            std::cerr << "Q4_K GEMV produced non-finite output\n";
            return 2;
        }
        const double tolerance = 5e-3 * std::max(1.0, std::fabs(static_cast<double>(reference[i])));
        if (std::fabs(static_cast<double>(value) - reference[i]) > tolerance) {
            std::cerr << "AVX2/scalar Q4_K parity failed at row " << i << '\n';
            return 3;
        }
    }
    std::vector<float> batched_a(rows), batched_b(rows);
    const ronin::gguf::TensorView* batch_weights[] = {&view, &view};
    float* batch_outputs[] = {batched_a.data(), batched_b.data()};
    if (!ronin::qwen35::q4k_gemv_multi_f32(
            batch_weights, batch_outputs, 2, input.data(), false, &error)) {
        std::cerr << "Batched Q4_K GEMV failed: " << error << '\\n';
        return 7;
    }
    for (std::size_t i = 0; i < rows; ++i) {
        const double tolerance = 5e-3 * std::max(1.0, std::fabs(static_cast<double>(output[i])));
        if (std::fabs(static_cast<double>(batched_a[i]) - output[i]) > tolerance ||
            std::fabs(static_cast<double>(batched_b[i]) - output[i]) > tolerance) {
            std::cerr << "Batched Q4_K GEMV parity failed at row " << i << '\\n';
            return 8;
        }
    }
    std::vector<float> dequantized(k);
    if (!ronin::qwen35::q4k_dequantize_row_f32(view, 0, dequantized.data(), &error)) {
        std::cerr << "Q4_K row dequantization failed: " << error << '\n';
        return 4;
    }
    double dequantized_dot = 0.0;
    for (std::size_t i = 0; i < k; ++i)
        dequantized_dot += static_cast<double>(dequantized[i]) * input[i];
    if (std::fabs(dequantized_dot - output[0]) >
        8e-3 * std::max(1.0, std::fabs(dequantized_dot))) {
        std::cerr << "Q4_K row dequantization/GEMV consistency failed\n";
        return 5;
    }
    if (ronin::qwen35::q4k_dequantize_row_f32(view, rows, dequantized.data(), &error)) {
        std::cerr << "Q4_K row dequantization accepted out-of-range row\n";
        return 6;
    }
    double checksum = 0.0;
    for (std::size_t i = 0; i < output.size(); ++i)
        checksum += output[i] * (1.0 + static_cast<double>(i) * 0.01);
    std::cout << "q4k_gemv_rows=" << rows << '\n'
              << "q4k_gemv_k=" << k << '\n'
              << "q4k_gemv_checksum=" << checksum << '\n'
              << "q4k_scalar_avx2_parity=PASS\n"
              << "q4k_projection_kernel=PASS\n";
    return 0;
}
