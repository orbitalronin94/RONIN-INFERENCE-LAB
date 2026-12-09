#include "qwen35_model.h"
#include "qwen35_q4k_projection.h"

#include <cmath>
#include <iostream>
#include <vector>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: qwen35-load-smoke MODEL.gguf\n";
        return 2;
    }
    ronin::qwen35::Qwen35Model model;
    std::string error;
    if (!model.load_q4km(argv[1], &error)) {
        std::cerr << "Qwen3.5 model load failed: " << error << '\n';
        return 10;
    }

    const auto* embedding = model.find_tensor("token_embd.weight");
    const auto* first_ffn = model.find_tensor("blk.0.ffn_down.weight");
    const auto* last_ffn = model.find_tensor("blk.31.ffn_down.weight");
    const auto* output_norm = model.find_tensor("output_norm.weight");
    if (!embedding || !first_ffn || !last_ffn || !output_norm ||
        !embedding->data || !first_ffn->data || !last_ffn->data || !output_norm->data) {
        std::cerr << "model tensor registry smoke check failed\n";
        return 11;
    }

    if (first_ffn->dimensions.size() != 2 || first_ffn->ggml_type != 12) {
        std::cerr << "first FFN-down tensor is not a 2-D Q4_K matrix\n";
        return 12;
    }
    const std::size_t projection_k = static_cast<std::size_t>(first_ffn->dimensions[0]);
    const std::size_t projection_rows = static_cast<std::size_t>(first_ffn->dimensions[1]);
    std::vector<float> projection_input(projection_k);
    std::vector<float> projection_output(projection_rows);
    for (std::size_t i = 0; i < projection_k; ++i)
        projection_input[i] = std::sin(static_cast<float>(i) * 0.001f);
    if (!ronin::qwen35::q4k_gemv_f32(
            *first_ffn, projection_input.data(), projection_output.data(), false, &error)) {
        std::cerr << "real Q4_K projection failed: " << error << '\n';
        return 13;
    }
    double projection_checksum = 0.0;
    for (std::size_t i = 0; i < projection_output.size(); ++i) {
        if (!std::isfinite(projection_output[i])) {
            std::cerr << "real Q4_K projection returned non-finite output\n";
            return 14;
        }
        projection_checksum += projection_output[i] * (1.0 + (i % 13) * 0.001);
    }

    std::cout << "model_architecture=qwen35\n"
              << "model_tensor_registry=" << model.tensor_count() << '\n'
              << "model_mmap_payload_bytes=" << model.mapped_payload_bytes() << '\n'
              << "embedding_type=" << embedding->ggml_type << '\n'
              << "first_ffn_down_bytes=" << first_ffn->bytes << '\n'
              << "last_ffn_down_bytes=" << last_ffn->bytes << '\n'
              << "output_norm_bytes=" << output_norm->bytes << '\n'
              << "qwen35_zero_copy_model_load=PASS\n";
    std::cout << "real_q4k_projection_rows=" << projection_rows << '\n'
              << "real_q4k_projection_k=" << projection_k << '\n'
              << "real_q4k_projection_checksum=" << projection_checksum << '\n'
              << "real_q4k_projection=PASS\n";
    return 0;
}
