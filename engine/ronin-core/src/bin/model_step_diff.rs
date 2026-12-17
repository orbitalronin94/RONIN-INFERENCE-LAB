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
    let expected_bytes = expected.checked_mul(4).ok_or("logit byte length overflow")?;
    if bytes.len() != expected_bytes {
        return Err(format!("{path} has {} bytes; expected {expected_bytes}", bytes.len()));
    }
    Ok(bytes.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect())
}

fn run(model_path: &str, expected_path: &str, token_id_path: &str) -> Result<(), String> {
    let token_id_text = fs::read_to_string(token_id_path)
        .map_err(|error| format!("cannot read oracle token ID: {error}"))?;
    let token_id: u32 = token_id_text.trim().parse()
        .map_err(|error| format!("invalid oracle token ID: {error}"))?;

    let mapping = MappedFile::open(model_path).map_err(|error| error.to_string())?;
    let gguf = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|error| error.to_string())?;
    let config = Qwen35Config::from_gguf(&gguf)?;
    let store = Qwen35TensorStore::new(&gguf, &mapping)?;
    let expected = read_vector(expected_path, config.vocab_size)?;
    let mut state = Qwen35SequenceState::new(&config, 8)?;
    let actual = forward_first_token(&store, &mut state, &config, token_id)?;

    if actual.logits.iter().chain(&expected).any(|value| !value.is_finite()) {
        return Err("full-model logits contain non-finite values".into());
    }
    let mut max_abs = 0.0f32;
    let mut sum_squared = 0.0f64;
    let mut max_relative = 0.0f32;
    for (&actual, &expected) in actual.logits.iter().zip(&expected) {
        let error = (actual - expected).abs();
        max_abs = max_abs.max(error);
        sum_squared += f64::from(error) * f64::from(error);
        max_relative = max_relative.max(error / expected.abs().max(1.0e-5));
    }
    let rmse = (sum_squared / actual.logits.len() as f64).sqrt();
    let expected_greedy = greedy_token(&expected)?;
    println!("full_model_token_id={token_id}");
    println!("full_model_greedy_token_ronin={}", actual.next_token_id);
    println!("full_model_greedy_token_llama={expected_greedy}");
    println!("full_model_logits_max_abs_error={max_abs:.9e}");
    println!("full_model_logits_rmse={rmse:.9e}");
    println!("full_model_logits_max_relative_error={max_relative:.9e}");
    if actual.next_token_id != expected_greedy {
        return Err("full-model greedy token differs from pinned llama.cpp".into());
    }
    if max_abs > 1.0e-2 || rmse > 1.0e-3 {
        return Err(format!("full-model logits differ from pinned llama.cpp: max_abs={max_abs}, rmse={rmse}"));
    }
    println!("full_model_logits_parity=PASS");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: model_step_diff MODEL.gguf LLAMA_LOGITS.f32 LLAMA_TOKEN_ID.txt");
        return ExitCode::from(64);
    }
    match run(&args[1], &args[2], &args[3]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("full-model differential failed: {error}");
            ExitCode::FAILURE
        }
    }
}
