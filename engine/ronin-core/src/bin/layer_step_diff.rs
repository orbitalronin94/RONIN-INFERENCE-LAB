use ronin_core::gguf::{MappedFile, ReadOptions};
use ronin_core::qwen35_attention::forward_full_attention_layer_token_trace;
use ronin_core::qwen35_config::Qwen35Config;
use ronin_core::qwen35_recurrent::forward_recurrent_layer_token_trace;
use ronin_core::qwen35_state::Qwen35SequenceState;
use ronin_core::qwen35_tensors::Qwen35TensorStore;
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

fn read_vector(path: &Path, expected: usize) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let expected_bytes = expected.checked_mul(4).ok_or("vector byte length overflow")?;
    if bytes.len() != expected_bytes {
        return Err(format!("{} has {} bytes; expected {expected_bytes}", path.display(), bytes.len()));
    }
    Ok(bytes.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect())
}

fn run(model_path: &str, input_dir: &str, trace_dir: &str) -> Result<(), String> {
    let mapping = MappedFile::open(model_path).map_err(|error| error.to_string())?;
    let gguf = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|error| error.to_string())?;
    let config = Qwen35Config::from_gguf(&gguf)?;
    let store = Qwen35TensorStore::new(&gguf, &mapping)?;
    let dir = Path::new(input_dir);
    let trace_path = Path::new(trace_dir);
    fs::create_dir_all(trace_path).map_err(|error| format!("cannot create trace directory: {error}"))?;
    let mut failures = Vec::new();

    for layer in 0..config.block_count - 1 {
        let input_path = dir.join(format!("layer-{layer:02}-input.f32"));
        let expected_path = dir.join(format!("layer-{:02}-input.f32", layer + 1));
        let input = read_vector(&input_path, config.embedding_length)?;
        let expected = read_vector(&expected_path, config.embedding_length)?;
        let mut state = Qwen35SequenceState::new(&config, 8)?;
        let actual = if config.recurrent_layers[layer] {
            forward_recurrent_layer_token_trace(&store, &mut state, &config, layer, &input, |name, values| {
                // llama.cpp names graph tensors with an unpadded decimal layer suffix.
                let path = trace_path.join(format!("{name}-{layer}.f32"));
                let mut bytes = Vec::with_capacity(values.len() * 4);
                for value in values { bytes.extend_from_slice(&value.to_le_bytes()); }
                if let Err(error) = fs::write(&path, bytes) {
                    eprintln!("failed to write {}: {error}", path.display());
                }
            })?
        } else {
            forward_full_attention_layer_token_trace(&store, &mut state, &config, layer, &input, |name, values| {
                let path = trace_path.join(format!("{name}-{layer}.f32"));
                let mut bytes = Vec::with_capacity(values.len() * 4);
                for value in values { bytes.extend_from_slice(&value.to_le_bytes()); }
                if let Err(error) = fs::write(&path, bytes) {
                    eprintln!("failed to write {}: {error}", path.display());
                }
            })?
        };
        let mut max_abs = 0.0f32;
        let mut sum_squared = 0.0f64;
        for (&actual, &expected) in actual.iter().zip(&expected) {
            let error = (actual - expected).abs();
            max_abs = max_abs.max(error);
            sum_squared += f64::from(error) * f64::from(error);
        }
        let rmse = (sum_squared / actual.len() as f64).sqrt();
        let kind = if config.recurrent_layers[layer] { "recurrent" } else { "full_attention" };
        println!("layer={layer} kind={kind} max_abs={max_abs:.9e} rmse={rmse:.9e}");
        if !max_abs.is_finite() || !rmse.is_finite() || max_abs > 1.0e-3 || rmse > 2.0e-4 {
            failures.push(format!("layer {layer}: max_abs={max_abs}, rmse={rmse}"));
        }
    }
    if failures.is_empty() {
        println!("all_intermediate_layers_parity=PASS");
    } else {
        println!("all_intermediate_layers_parity=FAIL");
        for failure in failures { println!("layer_failure={failure}"); }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: layer_step_diff MODEL.gguf LAYER_INPUT_DIR TRACE_OUTPUT_DIR");
        return ExitCode::from(64);
    }
    match run(&args[1], &args[2], &args[3]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("per-layer full-graph differential failed: {error}");
            ExitCode::FAILURE
        }
    }
}
