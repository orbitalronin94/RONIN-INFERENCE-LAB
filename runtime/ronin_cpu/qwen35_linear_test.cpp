#include "qwen35_linear.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
bool compare(const std::vector<float>& automatic,
             const std::vector<float>& scalar, const char* label) {
    for (std::size_t i = 0; i < automatic.size(); ++i) {
        if (!std::isfinite(automatic[i]) || !std::isfinite(scalar[i])) return false;
        const double tolerance = 1e-4 *
            std::max(1.0, std::fabs(static_cast<double>(scalar[i])));
        if (std::fabs(static_cast<double>(automatic[i]) - scalar[i]) > tolerance) {
            std::cerr << label << " mismatch at row " << i << '\n';
            return false;
        }
    }
    return true;
}
}

int main() {
    constexpr std::size_t k = 256;
    constexpr std::size_t rows = 16;
    std::mt19937 rng(0xBADC0DEu);
    std::uniform_real_distribution<float> float_dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> byte_dist(-127, 127);

    std::vector<float> input(k), f32_payload(k * rows);
    for (float& x : input) x = float_dist(rng);
    for (float& x : f32_payload) x = float_dist(rng);

    std::vector<std::uint8_t> q8_payload(rows * (k / 32) * 34);
    for (std::size_t block = 0; block < rows * (k / 32); ++block) {
        auto* p = q8_payload.data() + block * 34;
        p[0] = 0x00; p[1] = 0x3c; // fp16 scale = 1
        for (std::size_t i = 0; i < 32; ++i)
            p[2 + i] = static_cast<std::uint8_t>(
                static_cast<std::int8_t>(byte_dist(rng)));
    }

    ronin::gguf::TensorView q8_view;
    q8_view.data = q8_payload.data();
    q8_view.bytes = q8_payload.size();
    q8_view.ggml_type = 8;
    q8_view.dimensions = {k, rows};
    ronin::gguf::TensorView f32_view;
    f32_view.data = reinterpret_cast<const std::uint8_t*>(f32_payload.data());
    f32_view.bytes = f32_payload.size() * sizeof(float);
    f32_view.ggml_type = 0;
    f32_view.dimensions = {k, rows};

    std::vector<float> q8_auto(rows), q8_scalar(rows), f32_auto(rows), f32_scalar(rows);
    std::string error;
    if (!ronin::qwen35::linear_f32(q8_view, input.data(), q8_auto.data(), false, &error) ||
        !ronin::qwen35::linear_f32(q8_view, input.data(), q8_scalar.data(), true, &error) ||
        !ronin::qwen35::linear_f32(f32_view, input.data(), f32_auto.data(), false, &error) ||
        !ronin::qwen35::linear_f32(f32_view, input.data(), f32_scalar.data(), true, &error)) {
        std::cerr << "linear projection failed: " << error << '\n';
        return 1;
    }
    if (!compare(q8_auto, q8_scalar, "Q8_0") ||
        !compare(f32_auto, f32_scalar, "F32")) return 2;

    std::cout << "q8_0_linear_scalar_simd_parity=PASS\n"
              << "f32_linear_scalar_simd_parity=PASS\n"
              << "qwen35_linear_dispatch=PASS\n";
    return 0;
}
