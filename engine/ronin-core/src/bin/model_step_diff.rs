use ronin_core::gguf::{MappedFile, ReadOptions};
use ronin_core::qwen35_config::Qwen35Config;
use ronin_core::qwen35_model::forward_first_token;
use ronin_core::qwen35_output::greedy_token;
use ronin_core::qwen35_state::Qwen35SequenceState;
use ronin_core::qwen35_tensors::Qwen35TensorStore;
use std::env;
use std::fs;
use std::process::ExitCode;

fn read_vector(path: &str, expected: usize) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|error| format!("cannot read {path}: {error}"))?;
    let expected_bytes = expected.checked_mul(4).ok_or("vector byte length overflow")?;
    if bytes.len() != expected_bytes {
        return Err(format!("{path} has {} bytes; expected {expected_bytes}", bytes.len()));
    }
    Ok(bytes.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect())
}

fn compare_vectors(label: &str, actual: &[f32], expected: &[f32]) -> Result<(f32, f64), String> {
    if actual.len() != expected.len() {
        return Err(format!("{label} length mismatch: Ronin {} vs llama.cpp {}", actual.len(), expected.len()));
    }
    if actual.iter().chain(expected).any(|value| !value.is_finite()) {
        return Err(format!("{label} contains non-finite values"));
    }
    let mut max_abs = 0.0f32;
    let mut sum_squared = 0.0f64;
    for (&a, &b) in actual.iter().zip(expected) {
        let error = (a - b).abs();
        max_abs = max_abs.max(error);
        sum_squared += f64::from(error) * f64::from(error);
    }
    let rmse = (sum_squared / actual.len().max(1) as f64).sqrt();
    println!("{label}_max_abs_error={max_abs:.9e}");
    println!("{label}_rmse={rmse:.9e}");
    Ok((max_abs, rmse))
}

fn run(
    model_path: &str,
    expected_logits_path: &str,
    token_id_path: &str,
    expected_layer31_path: &str,
    expected_h_nextn_path: &str,
    expected_result_norm_path: &str,
) -> Result<(), String> {
    let token_id_text = fs::read_to_string(token_id_path)
        .map_err(|error| format!("cannot read oracle token ID: {error}"))?;
    let token_id: u32 = token_id_text.trim().parse()
        .map_err(|error| format!("invalid oracle token ID: {error}"))?;

    let mapping = MappedFile::open(model_path).map_err(|error| error.to_string())?;
    let gguf = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|error| error.to_string())?;
    let config = Qwen35Config::from_gguf(&gguf)?;
    let store = Qwen35TensorStore::new(&gguf, &mapping)?;
    let expected_logits = read_vector(expected_logits_path, config.vocab_size)?;
    let expected_layer31 = read_vector(expected_layer31_path, config.embedding_length)?;
    let expected_h_nextn = read_vector(expected_h_nextn_path, config.embedding_length)?;
    let expected_result_norm = read_vector(expected_result_norm_path, config.embedding_length)?;
    let mut state = Qwen35SequenceState::new(&config, 8)?;
    let actual = forward_first_token(&store, &mut state, &config, token_id)?;

    let (hidden_max, hidden_rmse) = compare_vectors(
        "final_layer31_output", &actual.hidden, &expected_layer31
    )?;
    let (h_nextn_max, h_nextn_rmse) = compare_vectors(
        "final_norm_h_nextn", &actual.normalized_hidden, &expected_h_nextn
    )?;
    let (result_norm_max, result_norm_rmse) = compare_vectors(
        "final_norm_result_norm", &actual.normalized_hidden, &expected_result_norm
    )?;
    let (logits_max, logits_rmse) = compare_vectors(
        "full_model_logits", &actual.logits, &expected_logits
    )?;

    let expected_greedy = greedy_token(&expected_logits)?;
    println!("full_model_token_id={token_id}");
    println!("full_model_greedy_token_ronin={}", actual.next_token_id);
    println!("full_model_greedy_token_llama={expected_greedy}");

    let mut failures = Vec::new();
    if hidden_max > 1.0e-3 || hidden_rmse > 2.0e-4 {
        failures.push("final decoder block output exceeds parity tolerance".to_string());
    } else {
        println!("final_layer31_output_parity=PASS");
    }
    if h_nextn_max > 1.0e-3 || h_nextn_rmse > 2.0e-4 {
        failures.push("final h_nextn normalization exceeds parity tolerance".to_string());
    } else {
        println!("final_norm_h_nextn_parity=PASS");
    }
    if result_norm_max > 1.0e-3 || result_norm_rmse > 2.0e-4 {
        failures.push("final result_norm normalization exceeds parity tolerance".to_string());
    } else {
        println!("final_norm_result_norm_parity=PASS");
    }
    if actual.next_token_id != expected_greedy {
        failures.push("full-model greedy token differs from pinned llama.cpp".to_string());
    }
    if logits_max > 1.0e-2 || logits_rmse > 1.0e-3 {
        failures.push(format!(
            "full-model logits exceed parity tolerance: max_abs={logits_max}, rmse={logits_rmse}"
        ));
    } else {
        println!("full_model_logits_parity=PASS");
    }
    if !failures.is_empty() {
        return Err(failures.join("; "));
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 7 {
        eprintln!("usage: model_step_diff MODEL.gguf LLAMA_LOGITS.f32 LLAMA_TOKEN_ID.txt LLAMA_POST_FFN_31.f32 LLAMA_H_NEXTN.f32 LLAMA_RESULT_NORM.f32");
        return ExitCode::from(64);
    }
    match run(&args[1], &args[2], &args[3], &args[4], &args[5], &args[6]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("full-model differential failed: {error}");
            ExitCode::FAILURE
        }
    }
}
