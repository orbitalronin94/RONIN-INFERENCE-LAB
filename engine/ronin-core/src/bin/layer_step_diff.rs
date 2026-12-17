use ronin_core::gguf::{MappedFile, ReadOptions};
use ronin_core::qwen35_attention::forward_full_attention_layer_token;
use ronin_core::qwen35_config::Qwen35Config;
use ronin_core::qwen35_recurrent::forward_recurrent_layer_token;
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

fn run(model_path: &str, layer: usize, input_path: &str, expected_path: &str) -> Result<(), String> {
    let mapping = MappedFile::open(model_path).map_err(|error| error.to_string())?;
    let gguf = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|error| error.to_string())?;
    let config = Qwen35Config::from_gguf(&gguf)?;
    if layer + 1 >= config.block_count {
        return Err("layer differential requires a captured next-layer input".into());
    }
    let store = Qwen35TensorStore::new(&gguf, &mapping)?;
    let input = read_vector(input_path, config.embedding_length)?;
    let expected = read_vector(expected_path, config.embedding_length)?;
    let mut state = Qwen35SequenceState::new(&config, 8)?;
    let actual = if config.recurrent_layers.get(layer).copied().unwrap_or(false) {
        forward_recurrent_layer_token(&store, &mut state, &config, layer, &input)?
    } else {
        forward_full_attention_layer_token(&store, &mut state, &config, layer, &input)?
    };

    if actual.iter().chain(&expected).any(|value| !value.is_finite()) {
        return Err(format!("layer {layer} contains non-finite values"));
    }
    let mut max_abs = 0.0f32;
    let mut sum_squared = 0.0f64;
    for (&actual, &expected) in actual.iter().zip(&expected) {
        let error = (actual - expected).abs();
        max_abs = max_abs.max(error);
        sum_squared += f64::from(error) * f64::from(error);
    }
    let rmse = (sum_squared / actual.len() as f64).sqrt();
    println!("layer={layer}");
    println!("layer_kind={}", if config.recurrent_layers[layer] { "recurrent" } else { "full_attention" });
    println!("layer_max_abs_error={max_abs:.9e}");
    println!("layer_rmse={rmse:.9e}");
    if max_abs > 1.0e-3 || rmse > 2.0e-4 {
        return Err(format!("layer {layer} differs from pinned llama.cpp: max_abs={max_abs}, rmse={rmse}"));
    }
    println!("layer_parity=PASS");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 {
        eprintln!("usage: layer_step_diff MODEL.gguf LAYER_INDEX INPUT.f32 EXPECTED_OUTPUT.f32");
        return ExitCode::from(64);
    }
    let layer: usize = match args[2].parse() {
        Ok(value) => value,
        Err(error) => {
            eprintln!("invalid layer index: {error}");
            return ExitCode::from(64);
        }
    };
    match run(&args[1], layer, &args[3], &args[4]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("layer differential failed: {error}");
            ExitCode::FAILURE
        }
    }
}
