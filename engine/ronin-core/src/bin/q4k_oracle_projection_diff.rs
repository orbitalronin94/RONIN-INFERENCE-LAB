use ronin_core::gguf::{MappedFile, ReadOptions};
use ronin_core::q4k::{q4k_gemv_f32, q4k_gemv_ggml_reference};
use ronin_core::q8_0::q8_0_gemv_f32;
use ronin_core::qwen35_config::Qwen35Config;
use ronin_core::qwen35_tensors::Qwen35TensorStore;
use std::env;
use std::fs;
use std::path::Path;

const MAX_ABS_TOLERANCE: f32 = 1.0e-3;
const RMSE_TOLERANCE: f64 = 2.0e-4;

fn read_vector(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(format!("{} is not a non-empty f32 vector", path.display()));
    }
    Ok(bytes.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect())
}

fn error_metrics(actual: &[f32], expected: &[f32]) -> Result<(f32, f64), String> {
    if actual.len() != expected.len() {
        return Err(format!("vector length mismatch: actual {} vs expected {}", actual.len(), expected.len()));
    }
    if actual.iter().chain(expected).any(|value| !value.is_finite()) {
        return Err("projection contains non-finite values".into());
    }
    let mut max_abs = 0.0f32;
    let mut sum_squared = 0.0f64;
    for (&a, &b) in actual.iter().zip(expected) {
        let error = (a - b).abs();
        max_abs = max_abs.max(error);
        sum_squared += f64::from(error) * f64::from(error);
    }
    Ok((max_abs, (sum_squared / actual.len().max(1) as f64).sqrt()))
}

fn compare_projection(
    store: &Qwen35TensorStore<'_>,
    oracle_dir: &Path,
    ronin_dir: &Path,
    layer: usize,
    tensor_suffix: &str,
    input_stage: &str,
    output_stage: &str,
) -> Result<(), String> {
    let tensor_name = format!("blk.{layer}.{tensor_suffix}.weight");
    let tensor = store.tensor(&tensor_name)?;
    let oracle_input = read_vector(&oracle_dir.join(format!("{input_stage}-{layer}.f32")))?;
    let ronin_input = read_vector(&ronin_dir.join(format!("{input_stage}-{layer}.f32")))?;
    let expected = read_vector(&oracle_dir.join(format!("{output_stage}-{layer}.f32")))?;

    for (input_label, input) in [("oracle_input", oracle_input.as_slice()), ("ronin_input", ronin_input.as_slice())] {
        let (native, reference) = match tensor.ggml_type() {
            12 => (
                q4k_gemv_f32(tensor.bytes(), tensor.dimensions(), input)
                    .map_err(|error| format!("native Q4_K {tensor_name} failed: {error}"))?,
                Some(q4k_gemv_ggml_reference(tensor.bytes(), tensor.dimensions(), input)
                    .map_err(|error| format!("GGML-reference Q4_K {tensor_name} failed: {error}"))?),
            ),
            8 => (
                q8_0_gemv_f32(tensor.bytes(), tensor.dimensions(), input)
                    .map_err(|error| format!("native Q8_0 {tensor_name} failed: {error}"))?,
                None,
            ),
            kind => {
                println!("projection={tensor_name} skipped_unsupported_type={kind}");
                return Ok(());
            }
        };
        let (native_max, native_rmse) = error_metrics(&native, &expected)?;
        let native_pass = native_max <= MAX_ABS_TOLERANCE && native_rmse <= RMSE_TOLERANCE;
        if let Some(reference) = reference {
            let (reference_max, reference_rmse) = error_metrics(&reference, &expected)?;
            let (simd_max, simd_rmse) = error_metrics(&native, &reference)?;
            let reference_pass = reference_max <= MAX_ABS_TOLERANCE && reference_rmse <= RMSE_TOLERANCE;
            println!(
                "projection={tensor_name} type=Q4_K input={input_label} native_max_abs={native_max:.9e} native_rmse={native_rmse:.9e} reference_max_abs={reference_max:.9e} reference_rmse={reference_rmse:.9e} native_vs_reference_max_abs={simd_max:.9e} native_vs_reference_rmse={simd_rmse:.9e} native_matches_llama={} ggml_reference_matches_llama={}",
                if native_pass { "PASS" } else { "FAIL" },
                if reference_pass { "PASS" } else { "FAIL" }
            );
        } else {
            println!(
                "projection={tensor_name} type=Q8_0 input={input_label} native_max_abs={native_max:.9e} native_rmse={native_rmse:.9e} native_matches_llama={}",
                if native_pass { "PASS" } else { "FAIL" }
            );
        }
    }
    Ok(())
}

fn run(model_path: &str, oracle_dir: &str, ronin_dir: &str) -> Result<(), String> {
    let mapping = MappedFile::open(model_path).map_err(|error| error.to_string())?;
    let gguf = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|error| error.to_string())?;
    let _config = Qwen35Config::from_gguf(&gguf)?;
    let store = Qwen35TensorStore::new(&gguf, &mapping)?;
    let oracle_dir = Path::new(oracle_dir);
    let ronin_dir = Path::new(ronin_dir);
    for layer in [28usize, 30usize] {
        compare_projection(&store, oracle_dir, ronin_dir, layer, "ssm_out", "final_output", "linear_attn_out")?;
        compare_projection(&store, oracle_dir, ronin_dir, layer, "ffn_gate", "attn_post_norm", "ffn_gate")?;
        compare_projection(&store, oracle_dir, ronin_dir, layer, "ffn_up", "attn_post_norm", "ffn_up")?;
        compare_projection(&store, oracle_dir, ronin_dir, layer, "ffn_down", "ffn_swiglu", "ffn_out")?;
    }
    println!("qwen35_oracle_projection_diagnostics=COMPLETE");
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: q4k_oracle_projection_diff MODEL.gguf LLAMA_STAGE_DIR RONIN_STAGE_DIR");
        return std::process::ExitCode::from(64);
    }
    match run(&args[1], &args[2], &args[3]) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Qwen3.5 oracle projection diagnostic failed: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
