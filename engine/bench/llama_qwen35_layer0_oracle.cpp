#include "llama.h"

#include <algorithm>

#include <cstdint>
#include <fstream>
#include <filesystem>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include <array>
#include <cctype>
#include <cstdlib>

struct TraceCapture {
    std::string directory;
    std::string final_directory;
    size_t written = 0;
};

static bool trace_eval_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    auto * capture = static_cast<TraceCapture *>(user_data);
    const std::string name(tensor->name);
    const size_t layer_separator = name.rfind('-');
    int layer_index = -1;
    if (layer_separator != std::string::npos && layer_separator + 1 < name.size()) {
        const std::string suffix = name.substr(layer_separator + 1);
        if (std::all_of(suffix.begin(), suffix.end(), [](unsigned char ch) { return std::isdigit(ch) != 0; })) {
            layer_index = std::atoi(suffix.c_str());
        }
    }
    // The pinned Qwen3.5-4B trunk has recurrent Gated DeltaNet blocks at
    // every index except the full-attention interval (3, 7, ..., 31).
    const bool target_layer = layer_index >= 0 && layer_index < 32;
    const bool target_final_block = name == "post_ffn-31";
    const bool target_final = name == "h_nextn" || name == "result_norm" || name == "result_output";
    if ((!target_layer && !target_final_block && !target_final) || tensor->type != GGML_TYPE_F32) return false;
    static const std::array<const char *, 34> wanted = {
        "attn_norm", "linear_attn_qkv_mixed", "z", "alpha", "beta",
        "beta_sigmoid", "gate", "conv_output_raw", "conv_output_silu",
        "q_conv_predelta", "k_conv_predelta", "v_conv_predelta",
        "attn_output", "final_output", "linear_attn_out", "attn_residual",
        "attn_post_norm", "ffn_gate", "ffn_up", "ffn_swiglu", "ffn_out", "post_ffn",
        "h_nextn", "result_norm", "result_output", "attn_qg", "attn_k_raw",
        "attn_v", "attn_query_raw", "attn_gate", "attn_query", "attn_key",
        "attn_context", "post_attention_norm"
    };
    const std::string base_name = target_final ? name : name.substr(0, layer_separator);
    bool selected = false;
    for (const char * label : wanted) {
        if (base_name == label) { selected = true; break; }
    }
    if (!selected) return false;
    if (ask) return true;
    if (!tensor->data) return false;
    const std::string target_directory = (target_final || target_final_block) ? capture->final_directory : capture->directory;
    const std::string path = target_directory + "/" + name + ".f32";
    std::ofstream output(path, std::ios::binary);
    if (!output) return false;
    output.write(reinterpret_cast<const char *>(tensor->data), static_cast<std::streamsize>(ggml_nbytes(tensor)));
    if (!output.good()) return false;
    capture->written++;
    return true;
}

static bool write_vector(const std::string & path, const float * values, size_t count) {
    std::ofstream output(path, std::ios::binary);
    if (!output) return false;
    output.write(reinterpret_cast<const char *>(values), static_cast<std::streamsize>(count * sizeof(float)));
    return output.good();
}

int main(int argc, char ** argv) {
    if (argc != 9) {
        std::cerr << "usage: llama_qwen35_layer0_oracle MODEL.gguf LAYER0_INPUT.f32 LAYER1_INPUT.f32 LAYER3_INPUT.f32 LAYER4_INPUT.f32 LOGITS.f32 TOKEN_ID.txt LAYER_INPUT_DIR\n";
        return 64;
    }

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        std::cerr << "failed to load full Qwen3.5 model\n";
        llama_backend_free();
        return 1;
    }

    TraceCapture trace_capture;
    trace_capture.directory = (std::filesystem::path(argv[8]) / "stages").string();
    trace_capture.final_directory = (std::filesystem::path(argv[8]) / "final-stages").string();
    std::filesystem::create_directories(trace_capture.directory);
    std::filesystem::create_directories(trace_capture.final_directory);

    auto context_params = llama_context_default_params();
    context_params.cb_eval = trace_eval_callback;
    context_params.cb_eval_user_data = &trace_capture;
    context_params.n_ctx = 64;
    context_params.n_batch = 1;
    context_params.n_ubatch = 1;
    context_params.n_seq_max = 1;
    context_params.n_threads = 4;
    context_params.n_threads_batch = 4;
    context_params.embeddings = false;
    context_params.type_k = GGML_TYPE_F16;
    context_params.type_v = GGML_TYPE_F16;
    context_params.no_perf = true;
    auto * context = llama_init_from_model(model, context_params);
    if (!context) {
        std::cerr << "failed to create Qwen3.5 context\n";
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> prompt_tokens(32);
    const std::string prompt = "Hello";
    const int32_t token_count = llama_tokenize(
        vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
        prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()),
        false, true);
    if (token_count <= 0) {
        std::cerr << "failed to tokenize oracle prompt: " << token_count << "\n";
        llama_free(context);
        llama_model_free(model);
        llama_backend_free();
        return 3;
    }
    llama_token token = prompt_tokens[0];

    llama_set_embeddings_layer_inp(context, 0, true);
    llama_set_embeddings_layer_inp(context, 1, true);
    llama_set_embeddings_layer_inp(context, 3, true);
    llama_set_embeddings_layer_inp(context, 4, true);
    for (int32_t layer = 0; layer < llama_model_n_layer(model); ++layer) {
        llama_set_embeddings_layer_inp(context, layer, true);
    }
    llama_batch batch = llama_batch_get_one(&token, 1);
    const int32_t decode_status = llama_decode(context, batch);
    if (decode_status != 0) {
        std::cerr << "llama_decode failed: " << decode_status << "\n";
        llama_free(context);
        llama_model_free(model);
        llama_backend_free();
        return 4;
    }
    llama_synchronize(context);

    const size_t hidden = llama_model_n_embd(model);
    const float * layer0_input = llama_get_embeddings_layer_inp(context, 0);
    const float * layer1_input = llama_get_embeddings_layer_inp(context, 1);
    const float * layer3_input = llama_get_embeddings_layer_inp(context, 3);
    const float * layer4_input = llama_get_embeddings_layer_inp(context, 4);
    if (!layer0_input || !layer1_input || !layer3_input || !layer4_input || hidden != 2560) {
        std::cerr << "layer input capture failed or hidden size mismatch: " << hidden << "\n";
        llama_free(context);
        llama_model_free(model);
        llama_backend_free();
        return 5;
    }
    std::filesystem::create_directories(argv[8]);
    for (int32_t layer = 0; layer < llama_model_n_layer(model); ++layer) {
        const float * layer_input = llama_get_embeddings_layer_inp(context, layer);
        if (!layer_input) {
            std::cerr << "missing captured input for layer " << layer << "\\n";
            llama_free(context);
            llama_model_free(model);
            llama_backend_free();
            return 9;
        }
        char filename[64];
        std::snprintf(filename, sizeof(filename), "layer-%02d-input.f32", layer);
        const std::string output_path = (std::filesystem::path(argv[8]) / filename).string();
        if (!write_vector(output_path, layer_input, hidden)) {
            std::cerr << "failed to write " << output_path << "\\n";
            llama_free(context);
            llama_model_free(model);
            llama_backend_free();
            return 10;
        }
    }

    std::cout << "oracle_all_layer_inputs_capture=PASS\n";

    std::cout << "oracle_stage_capture_count=" << trace_capture.written << "\n";
    if (trace_capture.written == 0) { std::cerr << "no recurrent stage tensors captured\n"; return 11; }

    const int32_t vocab_size = llama_vocab_n_tokens(vocab);
    const float * logits = llama_get_logits_ith(context, 0);
    if (!logits || vocab_size <= 0) {
        std::cerr << "full-model logits capture failed\n";
        llama_free(context);
        llama_model_free(model);
        llama_backend_free();
        return 6;
    }
    if (!write_vector(argv[2], layer0_input, hidden)
        || !write_vector(argv[3], layer1_input, hidden)
        || !write_vector(argv[4], layer3_input, hidden)
        || !write_vector(argv[5], layer4_input, hidden)
        || !write_vector(argv[6], logits, static_cast<size_t>(vocab_size))) {
        std::cerr << "failed to write captured layer/logit vectors\n";
        llama_free(context);
        llama_model_free(model);
        llama_backend_free();
        return 7;
    }
    {
        std::ofstream token_file(argv[7]);
        if (!token_file || !(token_file << token << "\n")) {
            std::cerr << "failed to write oracle token id\n";
            llama_free(context);
            llama_model_free(model);
            llama_backend_free();
            return 8;
        }
    }

    std::cout << "oracle_token_id=" << token << "\n";
    std::cout << "oracle_hidden_size=" << hidden << "\n";
    std::cout << "oracle_vocab_size=" << vocab_size << "\n";
    std::cout << "oracle_layer_capture=PASS\n";
    std::cout << "oracle_attention_layer_capture=PASS\n";
    std::cout << "oracle_logits_capture=PASS\n";

    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
