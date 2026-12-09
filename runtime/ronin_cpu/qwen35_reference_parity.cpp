#include "qwen35_session.h"

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

namespace {
struct Metrics {
    double max_abs = 0.0;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double max_ref_abs = 0.0;
    std::size_t ronin_top1 = 0;
    std::size_t reference_top1 = 0;
};

Metrics compare_logits(const std::vector<float>& ronin,
                       const float* reference, std::size_t count) {
    Metrics result;
    result.ronin_top1 = static_cast<std::size_t>(
        std::distance(ronin.begin(), std::max_element(ronin.begin(), ronin.end())));
    result.reference_top1 = static_cast<std::size_t>(
        std::distance(reference, std::max_element(reference, reference + count)));
    for (std::size_t i = 0; i < count; ++i) {
        const double a = ronin[i];
        const double b = reference[i];
        const double error = std::fabs(a - b);
        result.max_abs = std::max(result.max_abs, error);
        result.sum_abs += error;
        result.sum_sq += error * error;
        result.max_ref_abs = std::max(result.max_ref_abs, std::fabs(b));
    }
    return result;
}

void print_metrics(const char* path, std::size_t token_id, const Metrics& m, std::size_t count) {
    const double mae = m.sum_abs / static_cast<double>(count);
    const double rmse = std::sqrt(m.sum_sq / static_cast<double>(count));
    std::cout << "path=" << path << " token_id=" << token_id
              << " max_abs=" << m.max_abs
              << " mae=" << mae
              << " rmse=" << rmse
              << " max_reference_abs=" << m.max_ref_abs
              << " ronin_top1=" << m.ronin_top1
              << " llama_top1=" << m.reference_top1
              << " top1_match=" << (m.ronin_top1 == m.reference_top1 ? 1 : 0)
              << '\n';
}

void print_layer_metrics(const char* path, std::uint32_t token_id,
                          std::size_t layer, const float* ronin,
                          const float* reference, std::size_t count) {
    double max_abs = 0.0;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double error = std::fabs(static_cast<double>(ronin[i]) - reference[i]);
        max_abs = std::max(max_abs, error);
        sum_abs += error;
        sum_sq += error * error;
    }
    std::cout << "layer_path=" << path << " token_id=" << token_id
              << " layer=" << layer
              << " max_abs=" << max_abs
              << " mae=" << sum_abs / static_cast<double>(count)
              << " rmse=" << std::sqrt(sum_sq / static_cast<double>(count))
              << '\n';
}

void print_hidden_metrics(const char* path, std::uint32_t token_id,
                          const std::vector<float>& ronin,
                          const float* reference, std::size_t count) {
    double max_abs = 0.0;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double error = std::fabs(static_cast<double>(ronin[i]) - reference[i]);
        max_abs = std::max(max_abs, error);
        sum_abs += error;
        sum_sq += error * error;
    }
    std::cout << "hidden_path=" << path << " token_id=" << token_id
              << " hidden_max_abs=" << max_abs
              << " hidden_mae=" << sum_abs / static_cast<double>(count)
              << " hidden_rmse=" << std::sqrt(sum_sq / static_cast<double>(count))
              << '\n';
}
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: qwen35-reference-parity MODEL.gguf\n";
        return 2;
    }
    constexpr std::size_t vocab_size = 248320;
    // Use real tokenizer output rather than synthetic token IDs for the parity gate.
    const std::string prompt = "The capital of France is";
    std::string error;

    ronin::qwen35::Qwen35Model ronin_model;
    if (!ronin_model.load_q4km(argv[1], &error)) {
        std::cerr << "Ronin model load failed: " << error << '\n';
        return 3;
    }
    ronin::qwen35::Qwen35Session ronin_session;
    ronin::qwen35::Qwen35Session ronin_scalar_session;

    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model* reference_model = llama_model_load_from_file(argv[1], model_params);
    if (!reference_model) {
        std::cerr << "llama.cpp model load failed\n";
        llama_backend_free();
        return 4;
    }
    const llama_vocab* vocab = llama_model_get_vocab(reference_model);
    if (!vocab || static_cast<std::size_t>(llama_vocab_n_tokens(vocab)) != vocab_size) {
        std::cerr << "llama.cpp vocabulary size mismatch\n";
        llama_model_free(reference_model);
        llama_backend_free();
        return 5;
    }

    std::vector<llama_token> prompt_tokens(512);
    int32_t prompt_token_count = llama_tokenize(
        vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
        prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()), true, false);
    if (prompt_token_count < 0) {
        prompt_tokens.resize(static_cast<std::size_t>(-prompt_token_count));
        prompt_token_count = llama_tokenize(
            vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
            prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()), true, false);
    }
    if (prompt_token_count <= 0) {
        std::cerr << "llama.cpp prompt tokenization failed\n";
        llama_model_free(reference_model);
        llama_backend_free();
        return 12;
    }
    prompt_tokens.resize(static_cast<std::size_t>(prompt_token_count));
    std::cout << "prompt_text=" << prompt << "\n"
              << "prompt_token_count=" << prompt_tokens.size() << "\n";
    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = 64;
    context_params.n_batch = 1;
    context_params.n_ubatch = 1;
    context_params.n_seq_max = 1;
    context_params.n_threads = 4;
    context_params.n_threads_batch = 4;
    context_params.embeddings = true;
    llama_context* reference_context = llama_init_from_model(reference_model, context_params);
    if (!reference_context) {
        std::cerr << "llama.cpp context initialization failed\n";
        llama_model_free(reference_model);
        llama_backend_free();
        return 6;
    }
    for (std::uint32_t layer = 0; layer < 32; ++layer)
        llama_set_embeddings_layer_inp(reference_context, layer, true);

    std::vector<float> ronin_logits;
    std::vector<float> ronin_hidden;
    std::vector<float> ronin_layer_inputs;
    bool all_top1_match = true;
    for (const llama_token prompt_token : prompt_tokens) {
        const std::uint32_t token_id = static_cast<std::uint32_t>(prompt_token);
        if (!ronin_session.forward_token(ronin_model, token_id, ronin_logits,
                                          64, false, &error, &ronin_hidden, &ronin_layer_inputs)) {
            std::cerr << "Ronin token forward failed: " << error << '\n';
            llama_free(reference_context);
            llama_model_free(reference_model);
            llama_backend_free();
            return 7;
        }
        llama_token token = static_cast<llama_token>(token_id);
        llama_batch batch = llama_batch_get_one(&token, 1);
        const int decode_result = llama_decode(reference_context, batch);
        if (decode_result != 0) {
            std::cerr << "llama.cpp decode failed: " << decode_result << '\n';
            llama_free(reference_context);
            llama_model_free(reference_model);
            llama_backend_free();
            return 8;
        }
        const float* reference_logits = llama_get_logits_ith(reference_context, -1);
        const float* reference_hidden = llama_get_embeddings_ith(reference_context, -1);
        if (!reference_logits || !reference_hidden) {
            std::cerr << "llama.cpp returned null logits\n";
            llama_free(reference_context);
            llama_model_free(reference_model);
            llama_backend_free();
            return 9;
        }
        const Metrics automatic_metrics = compare_logits(ronin_logits, reference_logits, vocab_size);
        print_metrics("automatic", token_id, automatic_metrics, vocab_size);
        print_hidden_metrics("automatic", token_id, ronin_hidden,
                             reference_hidden, 2560);
        for (std::size_t layer = 0; layer < 32; ++layer) {
            const float* reference_layer = llama_get_embeddings_layer_inp(
                reference_context, static_cast<std::uint32_t>(layer));
            if (!reference_layer) {
                std::cerr << "llama.cpp returned null layer input for layer " << layer << '\n';
                llama_free(reference_context);
                llama_model_free(reference_model);
                llama_backend_free();
                return 11;
            }
            print_layer_metrics("automatic", token_id, layer,
                ronin_layer_inputs.data() + layer * 2560, reference_layer, 2560);
        }

        std::vector<float> scalar_logits;
        std::vector<float> scalar_hidden;
        std::vector<float> scalar_layer_inputs;
        if (!ronin_scalar_session.forward_token(ronin_model, token_id, scalar_logits,
                                                  64, true, &error, &scalar_hidden, &scalar_layer_inputs)) {
            std::cerr << "Ronin scalar token forward failed: " << error << '\n';
            llama_free(reference_context);
            llama_model_free(reference_model);
            llama_backend_free();
            return 10;
        }
        const Metrics scalar_metrics = compare_logits(scalar_logits, reference_logits, vocab_size);
        print_metrics("scalar", token_id, scalar_metrics, vocab_size);
        print_hidden_metrics("scalar", token_id, scalar_hidden,
                             reference_hidden, 2560);
        for (std::size_t layer = 0; layer < 32; ++layer) {
            const float* reference_layer = llama_get_embeddings_layer_inp(
                reference_context, static_cast<std::uint32_t>(layer));
            print_layer_metrics("scalar", token_id, layer,
                scalar_layer_inputs.data() + layer * 2560, reference_layer, 2560);
        }
        all_top1_match = all_top1_match &&
            automatic_metrics.ronin_top1 == automatic_metrics.reference_top1 &&
            scalar_metrics.ronin_top1 == scalar_metrics.reference_top1;
    }

    std::vector<llama_token> generated_tokens;
    constexpr std::size_t greedy_steps = 4;
    for (std::size_t step = 0; step < greedy_steps; ++step) {
        const std::uint32_t ronin_next = static_cast<std::uint32_t>(
            std::distance(ronin_logits.begin(),
                         std::max_element(ronin_logits.begin(), ronin_logits.end())));
        const float* current_reference_logits = llama_get_logits_ith(reference_context, -1);
        if (!current_reference_logits) {
            std::cerr << "llama.cpp returned null logits during greedy decode\n";
            llama_free(reference_context);
            llama_model_free(reference_model);
            llama_backend_free();
            return 13;
        }
        const std::uint32_t llama_next = static_cast<std::uint32_t>(
            std::distance(current_reference_logits,
                          std::max_element(current_reference_logits,
                                           current_reference_logits + vocab_size)));
        std::cout << "greedy_step=" << step
                  << " ronin_token=" << ronin_next
                  << " llama_token=" << llama_next
                  << " match=" << (ronin_next == llama_next ? 1 : 0) << '\n';
        if (ronin_next != llama_next) {
            all_top1_match = false;
            break;
        }
        generated_tokens.push_back(static_cast<llama_token>(ronin_next));
        if (!ronin_session.forward_token(ronin_model, ronin_next, ronin_logits,
                                         64, false, &error)) {
            std::cerr << "Ronin generated-token forward failed: " << error << '\n';
            llama_free(reference_context);
            llama_model_free(reference_model);
            llama_backend_free();
            return 14;
        }
        llama_token next_token = static_cast<llama_token>(ronin_next);
        llama_batch next_batch = llama_batch_get_one(&next_token, 1);
        const int next_decode = llama_decode(reference_context, next_batch);
        if (next_decode != 0) {
            std::cerr << "llama.cpp generated-token decode failed: " << next_decode << '\n';
            llama_free(reference_context);
            llama_model_free(reference_model);
            llama_backend_free();
            return 15;
        }
        const float* next_reference_logits = llama_get_logits_ith(reference_context, -1);
        if (!next_reference_logits) {
            std::cerr << "llama.cpp returned null generated-token logits\n";
            llama_free(reference_context);
            llama_model_free(reference_model);
            llama_backend_free();
            return 16;
        }
        const Metrics generated_metrics = compare_logits(
            ronin_logits, next_reference_logits, vocab_size);
        print_metrics("greedy_decode", ronin_next, generated_metrics, vocab_size);
        all_top1_match = all_top1_match &&
            generated_metrics.ronin_top1 == generated_metrics.reference_top1;
    }
    std::vector<char> generated_text(1024);
    int32_t generated_text_length = llama_detokenize(
        vocab, generated_tokens.data(), static_cast<int32_t>(generated_tokens.size()),
        generated_text.data(), static_cast<int32_t>(generated_text.size()), true, false);
    if (generated_text_length < 0) {
        generated_text.resize(static_cast<std::size_t>(-generated_text_length));
        generated_text_length = llama_detokenize(
            vocab, generated_tokens.data(), static_cast<int32_t>(generated_tokens.size()),
            generated_text.data(), static_cast<int32_t>(generated_text.size()), true, false);
    }
    if (generated_text_length >= 0) {
        std::cout << "generated_text="
                  << std::string(generated_text.data(),
                                 static_cast<std::size_t>(generated_text_length)) << '\n';
    } else {
        std::cerr << "llama.cpp generated text detokenization failed\n";
        llama_free(reference_context);
        llama_model_free(reference_model);
        llama_backend_free();
        return 17;
    }
    std::cout << "generated_token_count=" << generated_tokens.size() << '\n'
              << "qwen35_text_prompt_greedy_decode=" << (all_top1_match ? "PASS" : "DIVERGED") << '\n'
              << "qwen35_text_prompt_llama_reference_comparison=COMPLETE\n"
              << "qwen35_text_prompt_top1_match=" << (all_top1_match ? "PASS" : "FAIL") << '\n';

    // Paired end-to-end throughput benchmark. Every sample starts from a clean
    // recurrent/KV state; trial order alternates to reduce thermal/order bias.
    std::vector<llama_token> replay_tokens = prompt_tokens;
    replay_tokens.insert(replay_tokens.end(), generated_tokens.begin(), generated_tokens.end());
    if (replay_tokens.empty()) {
        std::cerr << "empty token stream for decode benchmark\n";
        llama_free(reference_context);
        llama_model_free(reference_model);
        llama_backend_free();
        return 18;
    }
    llama_context_params bench_params = llama_context_default_params();
    bench_params.n_ctx = 128;
    bench_params.n_batch = 1;
    bench_params.n_ubatch = 1;
    bench_params.n_seq_max = 1;
    bench_params.n_threads = 4;
    bench_params.n_threads_batch = 4;
    bench_params.embeddings = false;
    llama_context* bench_context = llama_init_from_model(reference_model, bench_params);
    if (!bench_context) {
        std::cerr << "llama.cpp benchmark context initialization failed\n";
        llama_free(reference_context);
        llama_model_free(reference_model);
        llama_backend_free();
        return 19;
    }
    ronin::qwen35::Qwen35Session bench_session;
    std::vector<float> bench_logits;
    constexpr std::size_t benchmark_repeats_per_trial = 4;
    constexpr std::size_t benchmark_trials = 8;
    const std::size_t benchmark_tokens =
        replay_tokens.size() * benchmark_repeats_per_trial;
    auto run_ronin_replay = [&]() {
        for (std::size_t rep = 0; rep < benchmark_repeats_per_trial; ++rep) {
            for (const llama_token token : replay_tokens) {
                if (!bench_session.forward_token(
                        ronin_model, static_cast<std::uint32_t>(token),
                        bench_logits, 128, false, &error))
                    return false;
            }
        }
        return true;
    };
    auto run_llama_replay = [&]() {
        for (std::size_t rep = 0; rep < benchmark_repeats_per_trial; ++rep) {
            for (llama_token token : replay_tokens) {
                llama_batch batch = llama_batch_get_one(&token, 1);
                if (llama_decode(bench_context, batch) != 0)
                    return false;
            }
        }
        return true;
    };
    // One-token stage profile to identify where the end-to-end time is spent.
    ronin::qwen35::Qwen35Session profile_session;
    std::vector<float> profile_logits;
    setenv("RONIN_PROFILE", "1", 1);
    const bool profile_ok = profile_session.forward_token(
        ronin_model, static_cast<std::uint32_t>(replay_tokens.front()),
        profile_logits, 128, false, &error);
    unsetenv("RONIN_PROFILE");
    if (!profile_ok) {
        std::cerr << "Ronin one-token profile failed: " << error << '\\n';
        llama_free(bench_context);
        llama_free(reference_context);
        llama_model_free(reference_model);
        llama_backend_free();
        return 20;
    }
    bench_session.reset();
    llama_memory_clear(llama_get_memory(bench_context), true);
    if (!run_ronin_replay() || !run_llama_replay()) {
        std::cerr << "decode benchmark warmup failed\n";
        llama_free(bench_context);
        llama_free(reference_context);
        llama_model_free(reference_model);
        llama_backend_free();
        return 20;
    }
    std::vector<double> ronin_samples;
    std::vector<double> llama_samples;
    ronin_samples.reserve(benchmark_trials);
    llama_samples.reserve(benchmark_trials);
    for (std::size_t trial = 0; trial < benchmark_trials; ++trial) {
        auto measure_ronin = [&]() {
            bench_session.reset();
            const auto begin = std::chrono::steady_clock::now();
            const bool ok = run_ronin_replay();
            const double seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - begin).count();
            if (!ok) return false;
            ronin_samples.push_back(seconds);
            return true;
        };
        auto measure_llama = [&]() {
            llama_memory_clear(llama_get_memory(bench_context), true);
            const auto begin = std::chrono::steady_clock::now();
            const bool ok = run_llama_replay();
            const double seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - begin).count();
            if (!ok) return false;
            llama_samples.push_back(seconds);
            return true;
        };
        const bool ok = (trial % 2 == 0)
            ? (measure_ronin() && measure_llama())
            : (measure_llama() && measure_ronin());
        if (!ok) {
            std::cerr << "paired decode benchmark trial failed: " << trial << '\n';
            llama_free(bench_context);
            llama_free(reference_context);
            llama_model_free(reference_model);
            llama_backend_free();
            return 21;
        }
    }
    auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        const std::size_t middle = values.size() / 2;
        return values.size() % 2
            ? values[middle] : (values[middle - 1] + values[middle]) * 0.5;
    };
    auto bounds = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return std::pair<double, double>{values.front(), values.back()};
    };
    const double ronin_median = median(ronin_samples);
    const double llama_median = median(llama_samples);
    const auto ronin_bounds = bounds(ronin_samples);
    const auto llama_bounds = bounds(llama_samples);
    const double ronin_tokens_per_second =
        static_cast<double>(benchmark_tokens) / ronin_median;
    const double llama_tokens_per_second =
        static_cast<double>(benchmark_tokens) / llama_median;
    std::cout << std::fixed << std::setprecision(4)
              << "benchmark_trials=" << benchmark_trials << '\n'
              << "benchmark_repeats_per_trial=" << benchmark_repeats_per_trial << '\n'
              << "benchmark_tokens_per_trial=" << benchmark_tokens << '\n'
              << "ronin_median_seconds=" << ronin_median << '\n'
              << "ronin_min_seconds=" << ronin_bounds.first << '\n'
              << "ronin_max_seconds=" << ronin_bounds.second << '\n'
              << "llama_median_seconds=" << llama_median << '\n'
              << "llama_min_seconds=" << llama_bounds.first << '\n'
              << "llama_max_seconds=" << llama_bounds.second << '\n'
              << "ronin_teacher_forced_tokens_per_second=" << ronin_tokens_per_second << '\n'
              << "llama_teacher_forced_tokens_per_second=" << llama_tokens_per_second << '\n'
              << "ronin_over_llama_speedup="
              << (llama_tokens_per_second > 0.0
                    ? ronin_tokens_per_second / llama_tokens_per_second : 0.0)
              << '\n'
              << "qwen35_decode_benchmark=PASS\n";
    llama_free(bench_context);
    llama_free(reference_context);
    llama_model_free(reference_model);
    llama_backend_free();
    return 0;
}
