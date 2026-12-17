use ronin_core::gguf::{MappedFile, ReadOptions};
use ronin_core::qwen35_config::Qwen35Config;
use ronin_core::qwen35_recurrent::forward_recurrent_layer_token;
use ronin_core::qwen35_output::token_embedding;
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

fn run(model_path: &str, input_path: &str, expected_path: &str, token_id: u32) -> Result<(), String> {
    let mapping = MappedFile::open(model_path).map_err(|error| error.to_string())?;
    let gguf = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|error| error.to_string())?;
    let config = Qwen35Config::from_gguf(&gguf)?;
    let store = Qwen35TensorStore::new(&gguf, &mapping)?;
    let input = read_vector(input_path, config.embedding_length)?;
    let expected = read_vector(expected_path, config.embedding_length)?;
    let embedding = token_embedding(&store, &config, token_id)?;
    let mut embedding_max_abs = 0.0f32;
    for (&actual, &expected) in embedding.iter().zip(&input) {
        embedding_max_abs = embedding_max_abs.max((actual - expected).abs());
    }
    println!("token_embedding_max_abs_error={embedding_max_abs:.9e}");
    if embedding_max_abs > 1.0e-5 {
        return Err(format!("Q4_K token embedding row differs from llama.cpp layer-0 input: max_abs={embedding_max_abs}"));
    }
    println!("token_embedding_parity=PASS");
    let mut state = Qwen35SequenceState::new(&config, 8)?;
    let actual = forward_recurrent_layer_token(&store, &mut state, &config, 0, &input)?;

    if actual.iter().chain(&expected).any(|value| !value.is_finite()) {
        return Err("recurrent layer differential contains non-finite values".into());
    }
    let mut max_abs = 0.0f32;
    let mut sum_squared = 0.0f64;
    let mut max_relative = 0.0f32;
    for (&actual, &expected) in actual.iter().zip(&expected) {
        let error = (actual - expected).abs();
        max_abs = max_abs.max(error);
        sum_squared += f64::from(error) * f64::from(error);
        max_relative = max_relative.max(error / expected.abs().max(1.0e-5));
    }
    let rmse = (sum_squared / actual.len() as f64).sqrt();
    println!("recurrent_layer0_max_abs_error={max_abs:.9e}");
    println!("recurrent_layer0_rmse={rmse:.9e}");
    println!("recurrent_layer0_max_relative_error={max_relative:.9e}");
    if max_abs > 1.0e-3 || rmse > 2.0e-4 {
        return Err(format!("Qwen3.5 recurrent layer 0 differs from pinned llama.cpp: max_abs={max_abs}, rmse={rmse}"));
    }
    println!("recurrent_layer0_parity=PASS");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 {
        eprintln!("usage: recurrent_layer_diff MODEL.gguf LAYER0_INPUT.f32 LAYER1_INPUT.f32 TOKEN_ID");
        return ExitCode::from(64);
    }
    let token_id = match args[4].parse::<u32>() {
        Ok(value) => value,
        Err(error) => { eprintln!("invalid token ID: {error}"); return ExitCode::from(64); }
    };
    match run(&args[1], &args[2], &args[3], token_id) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("recurrent layer differential failed: {error}");
            ExitCode::FAILURE
        }
    }
}
