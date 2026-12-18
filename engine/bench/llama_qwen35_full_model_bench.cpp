#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static double percentile(const std::vector<double> & v, double p) {
    const size_t i = static_cast<size_t>(std::ceil((v.size() - 1) * p));
    return v[std::min(i, v.size() - 1)];
}

int main(int argc, char ** argv) {
    if (argc != 2) { std::cerr << "usage: llama_qwen35_full_model_bench MODEL.gguf\n"; return 64; }
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::cerr << "model load failed\n"; llama_backend_free(); return 1; }
    auto cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 1; cp.n_ubatch = 1; cp.n_seq_max = 1;
    const char * thread_env = std::getenv("BENCH_THREADS");
    const int bench_threads = thread_env ? std::stoi(thread_env) : 4;
    if (bench_threads < 1 || bench_threads > 4) {
        std::cerr << "BENCH_THREADS must be between 1 and 4\n";
        llama_model_free(model); llama_backend_free(); return 64;
    }
    cp.n_threads = bench_threads; cp.n_threads_batch = bench_threads; cp.no_perf = true;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::cerr << "context creation failed\n"; llama_model_free(model); llama_backend_free(); return 2; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string prompt = "Hello";
    std::vector<llama_token> tokens(16);
    const int32_t n = llama_tokenize(vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
        tokens.data(), static_cast<int32_t>(tokens.size()), false, true);
    if (n <= 0) { std::cerr << "tokenization failed: " << n << "\n"; return 3; }
    llama_token token = tokens[0];
    llama_batch batch = llama_batch_get_one(&token, 1);
    for (int i = 0; i < 3; ++i) {
        llama_memory_clear(llama_get_memory(ctx), true);
        if (llama_decode(ctx, batch) != 0) { std::cerr << "warmup decode failed\n"; return 4; }
        llama_synchronize(ctx);
    }
    std::vector<double> samples; samples.reserve(15);
    llama_token greedy = -1;
    const int32_t vocab_size = llama_vocab_n_tokens(vocab);
    for (int i = 0; i < 15; ++i) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto start = std::chrono::steady_clock::now();
        if (llama_decode(ctx, batch) != 0) { std::cerr << "decode failed\n"; return 5; }
        llama_synchronize(ctx);
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
        const float * logits = llama_get_logits_ith(ctx, 0);
        if (!logits) { std::cerr << "missing logits\n"; return 6; }
        greedy = 0;
        for (int32_t j = 1; j < vocab_size; ++j) if (logits[j] > logits[greedy]) greedy = j;
    }
    std::sort(samples.begin(), samples.end());
    const double median = percentile(samples, 0.50);
    std::cout << "engine=llama.cpp\n";
    std::cout << "scope=full_model_single_token_forward\\n";
    std::cout << "threads=" << bench_threads << "\\n";
    std::cout << "warmup_iterations=3\nmeasured_iterations=15\n";
    std::cout << "median_ms=" << median << "\np90_ms=" << percentile(samples, 0.90) << "\n";
    std::cout << "tokens_per_second=" << 1000.0 / median << "\n";
    std::cout << "greedy_next_token_id=" << greedy << "\nstatus=PASS\n";
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
