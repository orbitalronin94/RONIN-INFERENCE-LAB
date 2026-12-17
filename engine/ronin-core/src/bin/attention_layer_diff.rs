use ronin_core::gguf::{MappedFile, ReadOptions};
use ronin_core::qwen35_attention::forward_full_attention_layer_token;
use ronin_core::qwen35_config::Qwen35Config;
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

fn run(model_path: &str, input_path: &str, expected_path: &str) -> Result<(), String> {
    let mapping = MappedFile::open(model_path).map_err(|error| error.to_string())?;
    let gguf = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|error| error.to_string())?;
    let config = Qwen35Config::from_gguf(&gguf)?;
    let store = Qwen35TensorStore::new(&gguf, &mapping)?;
    let input = read_vector(input_path, config.embedding_length)?;
    let expected = read_vector(expected_path, config.embedding_length)?;
    let mut state = Qwen35SequenceState::new(&config, 8)?;
    let actual = forward_full_attention_layer_token(&store, &mut state, &config, 3, &input)?;

    if actual.iter().chain(&expected).any(|value| !value.is_finite()) {
        return Err("full-attention layer differential contains non-finite values".into());
    }
    let mut max_abs = 0.0f32;
    let mut sum_squared = 0.0f64;
    for (&actual, &expected) in actual.iter().zip(&expected) {
        let error = (actual - expected).abs();
        max_abs = max_abs.max(error);
        sum_squared += f64::from(error) * f64::from(error);
    }
    let rmse = (sum_squared / actual.len() as f64).sqrt();
    println!("full_attention_layer3_max_abs_error={max_abs:.9e}");
    println!("full_attention_layer3_rmse={rmse:.9e}");
    if max_abs > 1.0e-3 || rmse > 2.0e-4 {
        return Err(format!("Qwen3.5 full-attention layer 3 differs from pinned llama.cpp: max_abs={max_abs}, rmse={rmse}"));
    }
    println!("full_attention_layer3_parity=PASS");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: attention_layer_diff MODEL.gguf LAYER3_INPUT.f32 LAYER4_INPUT.f32");
        return ExitCode::from(64);
    }
    match run(&args[1], &args[2], &args[3]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("full-attention layer differential failed: {error}");
            ExitCode::FAILURE
        }
    }
}
