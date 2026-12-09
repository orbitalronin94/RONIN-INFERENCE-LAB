#include "qwen35_model.h"
#include "qwen35_ffn.h"
#include "qwen35_recurrent_layer.h"
#include "qwen35_attention_layer.h"
#include "qwen35_session.h"
#include "qwen35_q4k_projection.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif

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
    std::vector<float> projection_reference(projection_rows);
    for (std::size_t i = 0; i < projection_k; ++i)
        projection_input[i] = std::sin(static_cast<float>(i) * 0.001f);

    auto run_projection = [&](bool force_scalar, std::vector<float>& destination,
                              double& elapsed_ms) {
        const auto start = std::chrono::steady_clock::now();
        const bool ok = ronin::qwen35::q4k_gemv_f32(
            *first_ffn, projection_input.data(), destination.data(),
            force_scalar, &error);
        elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        return ok;
    };

    double warmup_ms = 0.0;
    if (!run_projection(false, projection_output, warmup_ms) ||
        !run_projection(true, projection_reference, warmup_ms)) {
        std::cerr << "real Q4_K projection failed: " << error << '\n';
        return 13;
    }

    constexpr std::size_t repetitions = 7;
    std::array<double, repetitions> automatic_samples{};
    std::array<double, repetitions> scalar_samples{};
    for (std::size_t rep = 0; rep < repetitions; ++rep) {
        if (!run_projection(false, projection_output, automatic_samples[rep]) ||
            !run_projection(true, projection_reference, scalar_samples[rep])) {
            std::cerr << "real Q4_K projection failed: " << error << '\n';
            return 13;
        }
        for (std::size_t row = 0; row < projection_rows; ++row) {
            if (!std::isfinite(projection_output[row]) ||
                !std::isfinite(projection_reference[row])) {
                std::cerr << "real Q4_K projection returned non-finite output\n";
                return 14;
            }
            const double tolerance = 5e-3 *
                std::max(1.0, std::fabs(static_cast<double>(projection_reference[row])));
            if (std::fabs(static_cast<double>(projection_output[row]) -
                          projection_reference[row]) > tolerance) {
                std::cerr << "real Q4_K scalar/automatic parity failed at row "
                          << row << '\n';
                return 15;
            }
        }
    }
    std::sort(automatic_samples.begin(), automatic_samples.end());
    std::sort(scalar_samples.begin(), scalar_samples.end());
    const double automatic_median = automatic_samples[repetitions / 2];
    const double scalar_median = scalar_samples[repetitions / 2];
    const double speedup = automatic_median > 0.0
        ? scalar_median / automatic_median : 0.0;

    double projection_checksum = 0.0;
    for (std::size_t i = 0; i < projection_output.size(); ++i)
        projection_checksum += projection_output[i] * (1.0 + (i % 13) * 0.001);

    std::cout << "model_architecture=qwen35\n"
              << "model_tensor_registry=" << model.tensor_count() << '\n'
              << "model_mmap_payload_bytes=" << model.mapped_payload_bytes() << '\n'
              << "embedding_type=" << embedding->ggml_type << '\n'
              << "first_ffn_down_bytes=" << first_ffn->bytes << '\n'
              << "last_ffn_down_bytes=" << last_ffn->bytes << '\n'
              << "output_norm_bytes=" << output_norm->bytes << '\n'
              << "qwen35_zero_copy_model_load=PASS\n"
              << "real_q4k_projection_rows=" << projection_rows << '\n'
              << "real_q4k_projection_k=" << projection_k << '\n'
              << "real_q4k_projection_checksum=" << projection_checksum << '\n'
              << std::fixed << std::setprecision(4)
              << "real_q4k_auto_median_ms=" << automatic_median << '\n'
              << "real_q4k_scalar_median_ms=" << scalar_median << '\n'
              << "real_q4k_scalar_over_auto_speedup=" << speedup << '\n'
              << "real_q4k_repetitions=" << repetitions << '\n'
              << "real_q4k_scalar_auto_parity=PASS\n"
              << "real_q4k_projection=PASS\n";
    const auto* post_attention_norm =
        model.find_tensor("blk.0.post_attention_norm.weight");
    const auto* ffn_gate = model.find_tensor("blk.0.ffn_gate.weight");
    const auto* ffn_up = model.find_tensor("blk.0.ffn_up.weight");
    if (!post_attention_norm || !ffn_gate || !ffn_up) {
        std::cerr << "missing layer-0 FFN tensors in model registry\n";
        return 16;
    }
    constexpr std::size_t ffn_hidden = 2560;
    std::vector<float> ffn_residual(ffn_hidden);
    std::vector<float> ffn_output(ffn_hidden);
    std::vector<float> ffn_reference(ffn_hidden);
    for (std::size_t i = 0; i < ffn_hidden; ++i)
        ffn_residual[i] = std::sin(static_cast<float>(i) * 0.003f);

    auto run_ffn = [&](bool force_scalar, std::vector<float>& destination,
                       double& elapsed_ms) {
        const auto start = std::chrono::steady_clock::now();
        const bool ok = ronin::qwen35::ffn_block_f32(
            *post_attention_norm, *ffn_gate, *ffn_up, *first_ffn,
            ffn_residual.data(), destination.data(), force_scalar, &error);
        elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        return ok;
    };

    double ffn_warmup_ms = 0.0;
    if (!run_ffn(false, ffn_output, ffn_warmup_ms) ||
        !run_ffn(true, ffn_reference, ffn_warmup_ms)) {
        std::cerr << "real Qwen3.5 FFN subgraph failed: " << error << '\n';
        return 17;
    }
    constexpr std::size_t ffn_repetitions = 5;
    std::array<double, ffn_repetitions> ffn_auto_samples{};
    std::array<double, ffn_repetitions> ffn_scalar_samples{};
    for (std::size_t rep = 0; rep < ffn_repetitions; ++rep) {
        if (!run_ffn(false, ffn_output, ffn_auto_samples[rep]) ||
            !run_ffn(true, ffn_reference, ffn_scalar_samples[rep])) {
            std::cerr << "real Qwen3.5 FFN subgraph failed: " << error << '\n';
            return 17;
        }
        for (std::size_t row = 0; row < ffn_hidden; ++row) {
            if (!std::isfinite(ffn_output[row]) || !std::isfinite(ffn_reference[row])) {
                std::cerr << "real Qwen3.5 FFN returned non-finite output\n";
                return 18;
            }
            const double tolerance = 5e-3 *
                std::max(1.0, std::fabs(static_cast<double>(ffn_reference[row])));
            if (std::fabs(static_cast<double>(ffn_output[row]) -
                          ffn_reference[row]) > tolerance) {
                std::cerr << "real Qwen3.5 FFN scalar/automatic parity failed at row "
                          << row << '\n';
                return 19;
            }
        }
    }
    std::sort(ffn_auto_samples.begin(), ffn_auto_samples.end());
    std::sort(ffn_scalar_samples.begin(), ffn_scalar_samples.end());
    const double ffn_auto_median = ffn_auto_samples[ffn_repetitions / 2];
    const double ffn_scalar_median = ffn_scalar_samples[ffn_repetitions / 2];
    const double ffn_speedup = ffn_auto_median > 0.0
        ? ffn_scalar_median / ffn_auto_median : 0.0;
    double ffn_checksum = 0.0;
    for (std::size_t i = 0; i < ffn_output.size(); ++i)
        ffn_checksum += ffn_output[i] * (1.0 + (i % 13) * 0.001);

    std::cout << "real_qwen35_ffn_checksum=" << ffn_checksum << '\n'
              << std::fixed << std::setprecision(4)
              << "real_qwen35_ffn_auto_median_ms=" << ffn_auto_median << '\n'
              << "real_qwen35_ffn_scalar_median_ms=" << ffn_scalar_median << '\n'
              << "real_qwen35_ffn_scalar_over_auto_speedup=" << ffn_speedup << '\n'
              << "real_qwen35_ffn_repetitions=" << ffn_repetitions << '\n'
              << "real_qwen35_ffn_scalar_auto_parity=PASS\n"
              << "real_qwen35_ffn=PASS\n";
    std::vector<float> layer_input_0(ffn_hidden);
    std::vector<float> layer_input_1(ffn_hidden);
    std::vector<float> layer_auto_output(ffn_hidden);
    std::vector<float> layer_scalar_output(ffn_hidden);
    for (std::size_t i = 0; i < ffn_hidden; ++i) {
        layer_input_0[i] = std::sin(static_cast<float>(i) * 0.0017f);
        layer_input_1[i] = std::cos(static_cast<float>(i) * 0.0023f);
    }

    ronin::qwen35::Qwen35RecurrentState layer_auto_state;
    ronin::qwen35::Qwen35RecurrentState layer_scalar_state;
    const float* sequence_inputs[] = {layer_input_0.data(), layer_input_1.data()};
    for (std::size_t token = 0; token < 2; ++token) {
        if (!ronin::qwen35::recurrent_layer_step_f32(
                model, 0, layer_auto_state, sequence_inputs[token],
                layer_auto_output.data(), false, &error) ||
            !ronin::qwen35::recurrent_layer_step_f32(
                model, 0, layer_scalar_state, sequence_inputs[token],
                layer_scalar_output.data(), true, &error)) {
            std::cerr << "real Qwen3.5 recurrent layer step failed: " << error << '\n';
            return 20;
        }
        for (std::size_t i = 0; i < ffn_hidden; ++i) {
            if (!std::isfinite(layer_auto_output[i]) ||
                !std::isfinite(layer_scalar_output[i])) {
                std::cerr << "recurrent layer produced non-finite output\n";
                return 21;
            }
            const double tolerance = 8e-3 *
                std::max(1.0, std::fabs(static_cast<double>(layer_scalar_output[i])));
            if (std::fabs(static_cast<double>(layer_auto_output[i]) -
                          layer_scalar_output[i]) > tolerance) {
                std::cerr << "recurrent layer scalar/automatic parity failed at token "
                          << token << " row " << i << '\n';
                return 22;
            }
        }
    }

    for (std::size_t i = 0; i < layer_auto_state.conv_history.size(); ++i) {
        const double tolerance = 8e-3 *
            std::max(1.0, std::fabs(static_cast<double>(layer_scalar_state.conv_history[i])));
        if (std::fabs(static_cast<double>(layer_auto_state.conv_history[i]) -
                      layer_scalar_state.conv_history[i]) > tolerance) {
            std::cerr << "recurrent convolution state parity failed at element " << i << '\n';
            return 25;
        }
    }
    for (std::size_t i = 0; i < layer_auto_state.delta_state.size(); ++i) {
        const double tolerance = 8e-3 *
            std::max(1.0, std::fabs(static_cast<double>(layer_scalar_state.delta_state[i])));
        if (std::fabs(static_cast<double>(layer_auto_state.delta_state[i]) -
                      layer_scalar_state.delta_state[i]) > tolerance) {
            std::cerr << "Gated DeltaNet state parity failed at element " << i << '\n';
            return 26;
        }
    }

    constexpr std::size_t layer_repetitions = 3;
    std::array<double, layer_repetitions> layer_auto_samples{};
    std::array<double, layer_repetitions> layer_scalar_samples{};
    auto run_layer_once = [&](bool force_scalar,
                              ronin::qwen35::Qwen35RecurrentState& recurrent_state,
                              std::vector<float>& destination, double& elapsed_ms) {
        recurrent_state.reset();
        const auto start = std::chrono::steady_clock::now();
        const bool ok = ronin::qwen35::recurrent_layer_step_f32(
            model, 0, recurrent_state, layer_input_0.data(),
            destination.data(), force_scalar, &error);
        elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        return ok;
    };
    for (std::size_t rep = 0; rep < layer_repetitions; ++rep) {
        if (!run_layer_once(false, layer_auto_state, layer_auto_output, layer_auto_samples[rep]) ||
            !run_layer_once(true, layer_scalar_state, layer_scalar_output, layer_scalar_samples[rep])) {
            std::cerr << "Qwen3.5 recurrent layer benchmark failed: " << error << '\n';
            return 23;
        }
        for (std::size_t row = 0; row < ffn_hidden; ++row) {
            const double tolerance = 8e-3 *
                std::max(1.0, std::fabs(static_cast<double>(layer_scalar_output[row])));
            if (!std::isfinite(layer_auto_output[row]) ||
                !std::isfinite(layer_scalar_output[row]) ||
                std::fabs(static_cast<double>(layer_auto_output[row]) -
                          layer_scalar_output[row]) > tolerance) {
                std::cerr << "timed recurrent layer scalar/automatic parity failed at row "
                          << row << '\n';
                return 24;
            }
        }
    }
    std::sort(layer_auto_samples.begin(), layer_auto_samples.end());
    std::sort(layer_scalar_samples.begin(), layer_scalar_samples.end());
    const double layer_auto_median = layer_auto_samples[layer_repetitions / 2];
    const double layer_scalar_median = layer_scalar_samples[layer_repetitions / 2];
    const double layer_speedup = layer_auto_median > 0.0
        ? layer_scalar_median / layer_auto_median : 0.0;
    double layer_checksum = 0.0;
    for (std::size_t i = 0; i < layer_auto_output.size(); ++i)
        layer_checksum += layer_auto_output[i] * (1.0 + (i % 13) * 0.001);

    std::cout << "real_qwen35_recurrent_layer_checksum=" << layer_checksum << '\n'
              << std::fixed << std::setprecision(4)
              << "real_qwen35_recurrent_layer_auto_median_ms=" << layer_auto_median << '\n'
              << "real_qwen35_recurrent_layer_scalar_median_ms=" << layer_scalar_median << '\n'
              << "real_qwen35_recurrent_layer_scalar_over_auto_speedup=" << layer_speedup << '\n'
              << "real_qwen35_recurrent_layer_repetitions=" << layer_repetitions << '\n'
              << "real_qwen35_recurrent_layer_stateful_parity=PASS\n"
              << "real_qwen35_recurrent_layer=PASS\n";
    ronin::qwen35::Qwen35AttentionState attention_auto_state;
    ronin::qwen35::Qwen35AttentionState attention_scalar_state;
    std::vector<float> attention_auto_output(ffn_hidden);
    std::vector<float> attention_scalar_output(ffn_hidden);
    for (std::size_t token = 0; token < 2; ++token) {
        const float* token_input = sequence_inputs[token];
        if (!ronin::qwen35::full_attention_layer_step_f32(
                model, 3, attention_auto_state, token_input,
                attention_auto_output.data(), 16, false, &error) ||
            !ronin::qwen35::full_attention_layer_step_f32(
                model, 3, attention_scalar_state, token_input,
                attention_scalar_output.data(), 16, true, &error)) {
            std::cerr << "real Qwen3.5 full-attention layer step failed: " << error << '\n';
            return 30;
        }
        for (std::size_t i = 0; i < ffn_hidden; ++i) {
            const double tolerance = 8e-3 *
                std::max(1.0, std::fabs(static_cast<double>(attention_scalar_output[i])));
            if (!std::isfinite(attention_auto_output[i]) ||
                !std::isfinite(attention_scalar_output[i]) ||
                std::fabs(static_cast<double>(attention_auto_output[i]) -
                          attention_scalar_output[i]) > tolerance) {
                std::cerr << "full-attention scalar/automatic parity failed at token "
                          << token << " row " << i << '\n';
                return 31;
            }
        }
    }
    if (attention_auto_state.token_count != 2 ||
        attention_auto_state.keys.size() != 2 * 4 * 256 ||
        attention_auto_state.values.size() != 2 * 4 * 256) {
        std::cerr << "full-attention KV cache dimensions are invalid\n";
        return 32;
    }

    constexpr std::size_t attention_repetitions = 3;
    std::array<double, attention_repetitions> attention_auto_samples{};
    std::array<double, attention_repetitions> attention_scalar_samples{};
    auto run_attention_once = [&](bool force_scalar,
                                  ronin::qwen35::Qwen35AttentionState& cache,
                                  std::vector<float>& destination,
                                  double& elapsed_ms) {
        cache.reset();
        const auto start = std::chrono::steady_clock::now();
        const bool ok = ronin::qwen35::full_attention_layer_step_f32(
            model, 3, cache, layer_input_0.data(), destination.data(),
            16, force_scalar, &error);
        elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        return ok;
    };
    for (std::size_t rep = 0; rep < attention_repetitions; ++rep) {
        if (!run_attention_once(false, attention_auto_state, attention_auto_output,
                                attention_auto_samples[rep]) ||
            !run_attention_once(true, attention_scalar_state, attention_scalar_output,
                                attention_scalar_samples[rep])) {
            std::cerr << "Qwen3.5 full-attention benchmark failed: " << error << '\n';
            return 33;
        }
        for (std::size_t row = 0; row < ffn_hidden; ++row) {
            const double tolerance = 8e-3 *
                std::max(1.0, std::fabs(static_cast<double>(attention_scalar_output[row])));
            if (!std::isfinite(attention_auto_output[row]) ||
                !std::isfinite(attention_scalar_output[row]) ||
                std::fabs(static_cast<double>(attention_auto_output[row]) -
                          attention_scalar_output[row]) > tolerance) {
                std::cerr << "timed full-attention parity failed at row " << row << '\n';
                return 34;
            }
        }
    }
    std::sort(attention_auto_samples.begin(), attention_auto_samples.end());
    std::sort(attention_scalar_samples.begin(), attention_scalar_samples.end());
    const double attention_auto_median = attention_auto_samples[attention_repetitions / 2];
    const double attention_scalar_median = attention_scalar_samples[attention_repetitions / 2];
    const double attention_speedup = attention_auto_median > 0.0
        ? attention_scalar_median / attention_auto_median : 0.0;
    double attention_checksum = 0.0;
    for (std::size_t i = 0; i < attention_auto_output.size(); ++i)
        attention_checksum += attention_auto_output[i] * (1.0 + (i % 11) * 0.001);
    std::cout << "real_qwen35_full_attention_checksum=" << attention_checksum << '\n'
              << std::fixed << std::setprecision(4)
              << "real_qwen35_full_attention_auto_median_ms=" << attention_auto_median << '\n'
              << "real_qwen35_full_attention_scalar_median_ms=" << attention_scalar_median << '\n'
              << "real_qwen35_full_attention_scalar_over_auto_speedup=" << attention_speedup << '\n'
              << "real_qwen35_full_attention_repetitions=" << attention_repetitions << '\n'
              << "real_qwen35_full_attention_kv_cache=PASS\n"
              << "real_qwen35_full_attention=PASS\n";

#if defined(_OPENMP)
    const int configured_omp_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    ronin::qwen35::Qwen35Session single_thread_session;
    std::vector<float> single_thread_logits;
    const auto single_thread_start = std::chrono::steady_clock::now();
    if (!single_thread_session.forward_token(model, 1, single_thread_logits,
                                               16, false, &error)) {
        std::cerr << "single-thread full Qwen3.5 token execution failed: " << error << '\\n';
        return 39;
    }
    const double single_thread_token_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - single_thread_start).count();
    omp_set_num_threads(configured_omp_threads);
    std::cout << "qwen35_openmp_max_threads=" << configured_omp_threads << '\\n'
              << "qwen35_full_32_layer_single_thread_ms=" << single_thread_token_ms << '\\n';
#endif

    ronin::qwen35::Qwen35Session full_session;
    std::vector<float> full_logits;
    const auto full_start = std::chrono::steady_clock::now();
    if (!full_session.forward_token(model, 1, full_logits, 16, false, &error)) {
        std::cerr << "full 32-layer Qwen3.5 token execution failed: " << error << '\n';
        return 40;
    }
    const double full_token_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - full_start).count();
    if (full_session.tokens_seen() != 1 || full_logits.size() != 248320) {
        std::cerr << "full Qwen3.5 token output dimensions are invalid\n";
        return 41;
    }
    const auto best_logit = std::max_element(full_logits.begin(), full_logits.end());
    const std::size_t best_token = static_cast<std::size_t>(
        std::distance(full_logits.begin(), best_logit));
    double logits_checksum = 0.0;
    for (std::size_t i = 0; i < full_logits.size(); ++i)
        logits_checksum += static_cast<double>(full_logits[i]) *
                           (1.0 + static_cast<double>(i % 17) * 0.0001);

    const auto decode_start = std::chrono::steady_clock::now();
    if (!full_session.forward_token(model, 2, full_logits, 16, false, &error)) {
        std::cerr << "second stateful Qwen3.5 decode token failed: " << error << '\n';
        return 42;
    }
    const double decode_token_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - decode_start).count();
    if (full_session.tokens_seen() != 2 || full_logits.size() != 248320) {
        std::cerr << "stateful Qwen3.5 decode count/logit shape is invalid\n";
        return 43;
    }
    const auto second_best_logit = std::max_element(full_logits.begin(), full_logits.end());
    const std::size_t second_best_token = static_cast<std::size_t>(
        std::distance(full_logits.begin(), second_best_logit));
    double second_logits_checksum = 0.0;
    for (std::size_t i = 0; i < full_logits.size(); ++i) {
        if (!std::isfinite(full_logits[i])) {
            std::cerr << "second Qwen3.5 token produced a non-finite logit\n";
            return 44;
        }
        second_logits_checksum += static_cast<double>(full_logits[i]) *
                                  (1.0 + static_cast<double>(i % 17) * 0.0001);
    }
    std::cout << "qwen35_full_32_layer_logits=" << 248320 << '\n'
              << "qwen35_full_32_layer_argmax=" << best_token << '\n'
              << "qwen35_full_32_layer_checksum=" << logits_checksum << '\n'
              << "qwen35_full_32_layer_single_token_ms=" << full_token_ms << '\n'
              << "qwen35_full_32_layer_second_argmax=" << second_best_token << '\n'
              << "qwen35_full_32_layer_second_checksum=" << second_logits_checksum << '\n'
              << std::fixed << std::setprecision(3)
              << "qwen35_full_32_layer_decode_token_ms=" << decode_token_ms << '\n'
              << "qwen35_full_32_layer_stateful_two_token_execution=PASS\n";

    std::cout << "tensor_inventory_begin\n";
    for (const auto& descriptor : model.gguf_file().tensors) {
        std::cout << "tensor=" << descriptor.name
                  << "|type=" << descriptor.ggml_type << "|dims=";
        for (std::size_t dimension = 0; dimension < descriptor.dimensions.size(); ++dimension) {
            if (dimension) std::cout << 'x';
            std::cout << descriptor.dimensions[dimension];
        }
        std::cout << '\n';
    }
    std::cout << "tensor_inventory_end\n";
    return 0;
}
