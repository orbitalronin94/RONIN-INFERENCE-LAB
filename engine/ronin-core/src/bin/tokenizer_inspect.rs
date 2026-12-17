use ronin_core::gguf::{MappedFile, ReadOptions};
use ronin_core::tokenizer::{Qwen35Tokenizer, TokenizerMetadata};
use ronin_core::chat_template::{ChatMessage, ChatRole, ChatTemplateOptions, Qwen35ChatTemplate};
use ronin_core::qwen35_config::Qwen35Config;
use ronin_core::qwen35_manifest::Qwen35Manifest;
use ronin_core::qwen35_tensors::Qwen35TensorStore;
use ronin_core::qwen35_state::Qwen35SequenceState;
use ronin_core::qwen35_recurrent::forward_recurrent_layer_token;
use ronin_core::qwen35_output::{greedy_token, output_logits, token_embedding};
use std::env;
use std::process::ExitCode;

fn inspect(path: &str) -> Result<(), String> {
    let mapping = MappedFile::open(path).map_err(|e| e.to_string())?;
    let gguf = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|e| e.to_string())?;
    let model_config = Qwen35Config::from_gguf(&gguf)?;
    let manifest = Qwen35Manifest::from_gguf(&gguf)?;
    let tensors = Qwen35TensorStore::new(&gguf, &mapping)?;
    let embedding = tensors.tensor("token_embd.weight")?;
    let recurrent_qkv = tensors.layer_tensor(0, "attn_qkv.weight")?;
    let attention_q = tensors.layer_tensor(3, "attn_q.weight")?;
    let mut sequence_state = Qwen35SequenceState::new(&model_config, 8)?;
    let layer_input: Vec<f32> = (0..model_config.embedding_length)
        .map(|index| ((index as f32) * 0.017).sin() * 0.1)
        .collect();
    let layer_output = forward_recurrent_layer_token(
        &tensors, &mut sequence_state, &model_config, 0, &layer_input,
    )?;
    let embedding_smoke = token_embedding(&tensors, &model_config, 42)?;
    if embedding_smoke.len() != model_config.embedding_length
        || embedding_smoke.iter().any(|value| !value.is_finite()) {
        return Err("real Qwen3.5 token embedding lookup produced invalid values".into());
    }
    let logits_smoke = output_logits(&tensors, &model_config, &layer_output)?;
    if logits_smoke.len() != model_config.vocab_size
        || logits_smoke.iter().any(|value| !value.is_finite()) {
        return Err("real Qwen3.5 tied output projection produced invalid logits".into());
    }
    let greedy_smoke = greedy_token(&logits_smoke)?;
    if greedy_smoke as usize >= model_config.vocab_size {
        return Err("greedy sampler selected an out-of-vocabulary token".into());
    }
    if layer_output.len() != model_config.embedding_length || layer_output.iter().any(|value| !value.is_finite()) {
        return Err("real Qwen3.5 recurrent layer smoke produced invalid hidden state".into());
    }
    for tensor in [&embedding, &recurrent_qkv, &attention_q] {
        if tensor.byte_len() == 0 {
            return Err(format!("mapped tensor has empty payload: {}", tensor.name()));
        }
    }
    let tokenizer = TokenizerMetadata::from_gguf(&gguf)?;
    let executable = Qwen35Tokenizer::from_metadata(tokenizer.clone())?;
    let smoke_text = "Ronin Qwen35 tokenizer smoke test. 123\n";
    let smoke_ids = executable.encode(smoke_text, false)?;
    if smoke_ids.is_empty() { return Err("executable tokenizer returned no tokens for non-empty input".into()); }
    if executable.decode(&smoke_ids, false)? != smoke_text {
        return Err("tokenizer encode/decode smoke round-trip mismatch".into());
    }

    let template = Qwen35ChatTemplate::from_metadata(&tokenizer)?;
    let messages = [
        ChatMessage::new(ChatRole::System, "You are a helpful assistant."),
        ChatMessage::new(ChatRole::User, "Reply with exactly: Ronin tokenizer ready."),
    ];
    let prompt = template.render(&messages, ChatTemplateOptions::default())?;
    let prompt_ids = executable.encode_with_options(&prompt, false, true)?;
    if prompt_ids.is_empty() || executable.decode(&prompt_ids, false)? != prompt {
        return Err("rendered chat prompt failed tokenizer round-trip".into());
    }

    println!("architecture=qwen35");
    println!("block_count={}", model_config.block_count);
    println!("embedding_length={}", model_config.embedding_length);
    println!("feed_forward_length={}", model_config.feed_forward_length);
    println!("attention_head_count={}", model_config.attention_head_count);
    println!("attention_head_count_kv={}", model_config.attention_head_count_kv);
    println!("recurrent_layer_count={}", model_config.recurrent_layers.iter().filter(|value| **value).count());
    println!("full_attention_layers={:?}", model_config.full_attention_layer_indices());
    println!("manifest_tensor_count={}", manifest.tensor_count);
    println!("manifest_recurrent_layer_count={}", manifest.recurrent_layer_count);
    println!("manifest_full_attention_layer_count={}", manifest.full_attention_layer_count);
    println!("zero_copy_tensor_store=PASS");
    println!("tensor_store_count={}", tensors.tensor_count());
    println!("token_embedding_payload_bytes={}", embedding.byte_len());
    println!("recurrent_qkv_payload_bytes={}", recurrent_qkv.byte_len());
    println!("full_attention_q_payload_bytes={}", attention_q.byte_len());
    println!("sequence_state=PASS");
    println!("sequence_state_bytes={}", sequence_state.estimated_bytes());
    println!("sequence_state_recurrent_layers={}", sequence_state.recurrent_layers.len());
    println!("sequence_state_attention_layers={}", sequence_state.attention_layers.len());
    println!("recurrent_layer0=PASS");
    println!("recurrent_layer0_output_length={}", layer_output.len());
    println!("token_embedding_lookup=PASS");
    println!("token_embedding_length={}", embedding_smoke.len());
    println!("tied_output_logits=PASS");
    println!("logits_length={}", logits_smoke.len());
    println!("greedy_sampler=PASS");
    println!("greedy_token_id={}", greedy_smoke);
    println!("tokenizer_model={}", tokenizer.model);
    println!("tokenizer_pre={}", tokenizer.pre);
    println!("vocab_size={}", tokenizer.vocab_size());
    println!("merge_count={}", tokenizer.merges.len());
    println!("bos_token_id={:?}", tokenizer.bos_token_id);
    println!("eos_token_id={}", tokenizer.eos_token_id);
    println!("padding_token_id={:?}", tokenizer.padding_token_id);
    println!("add_bos_token={}", tokenizer.add_bos_token);
    println!("add_eos_token={}", tokenizer.add_eos_token);
    println!("chat_template_bytes={}", tokenizer.chat_template.len());
    println!("executable_tokenizer=PASS");
    println!("chat_template_render=PASS");
    println!("rendered_prompt_token_count={}", prompt_ids.len());
    println!("smoke_token_count={}", smoke_ids.len());
    println!("status=PASS");
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args();
    let program = args.next().unwrap_or_else(|| "ronin-tokenizer-inspect".into());
    let Some(path) = args.next() else {
        eprintln!("usage: {program} MODEL.gguf");
        return ExitCode::from(64);
    };
    if args.next().is_some() {
        eprintln!("usage: {program} MODEL.gguf");
        return ExitCode::from(64);
    }
    match inspect(&path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("tokenizer metadata audit failed: {error}");
            ExitCode::FAILURE
        }
    }
}
