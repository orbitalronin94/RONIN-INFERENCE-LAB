#include "qwen35_model.h"

#include <iostream>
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

    std::cout << "model_architecture=qwen35\n"
              << "model_tensor_registry=" << model.tensor_count() << '\n'
              << "model_mmap_payload_bytes=" << model.mapped_payload_bytes() << '\n'
              << "embedding_type=" << embedding->ggml_type << '\n'
              << "first_ffn_down_bytes=" << first_ffn->bytes << '\n'
              << "last_ffn_down_bytes=" << last_ffn->bytes << '\n'
              << "output_norm_bytes=" << output_norm->bytes << '\n'
              << "qwen35_zero_copy_model_load=PASS\n";
    return 0;
}
