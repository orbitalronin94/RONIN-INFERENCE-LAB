#include "llama.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

static const std::vector<std::string> corpus = {
    "Hello, world!",
    "¿Qué tal? Español: acción, pingüino, niño.",
    "Qwen3.5 uses 4B parameters; version 2026-12-17.",
    "line one\nline two\t  trailing  ",
    "你好，世界！",
    "こんにちは、世界！",
    "Cafe\xCC\x81 and café",
    "emoji 🧪🚀 — symbols <> {} []",
    "don't we're I'LL",
    "1234567890 00042",
    "<|im_start|>assistant\n<think>\nReady.",
    "Mix: ñ, e\xCC\x81, 漢字, 42, tabs\tand spaces.",
};

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::cerr << "usage: llama_tokenizer_corpus MODEL.gguf\n";
        return 64;
    }
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.use_mmap = true;
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    if (!model) {
        std::cerr << "failed to load vocab-only model\n";
        llama_backend_free();
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    for (size_t index = 0; index < corpus.size(); ++index) {
        std::vector<llama_token> tokens(32768);
        const auto & text = corpus[index];
        const int32_t count = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                                             tokens.data(), static_cast<int32_t>(tokens.size()),
                                             false, true);
        if (count < 0) {
            std::cerr << "tokenization failed or output buffer too small for case " << index << ": " << count << "\n";
            llama_model_free(model);
            llama_backend_free();
            return 2;
        }
        std::cout << "case" << index << "=";
        for (int32_t i = 0; i < count; ++i) {
            if (i) std::cout << ",";
            std::cout << tokens[static_cast<size_t>(i)];
        }
        std::cout << "\n";
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
