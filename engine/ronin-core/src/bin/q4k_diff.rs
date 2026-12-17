use ronin_core::formats::{BlockQ4K, BlockQ8K};
use ronin_core::gguf::{parse, MappedFile, ReadOptions};
use ronin_core::q4k::{dot_q4k_q8k_ggml_reference, dot_q4k_q8k_scalar, q4k_gemv_f32, q4k_gemv_ggml_reference};
use std::env;
use std::fs;
use std::process::ExitCode;

fn next(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as u32
}

fn block_from_bytes(bytes: &[u8]) -> Result<BlockQ4K, String> {
    if bytes.len() != 144 { return Err(format!("Q4_K block has {} bytes, expected 144", bytes.len())); }
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&bytes[4..16]);
    let mut qs = [0u8; 128];
    qs.copy_from_slice(&bytes[16..144]);
    Ok(BlockQ4K {
        d: u16::from_le_bytes([bytes[0], bytes[1]]),
        dmin: u16::from_le_bytes([bytes[2], bytes[3]]),
        scales,
        qs,
    })
}

fn check(path: &str) -> Result<(), String> {
    let mapping = MappedFile::open(path).map_err(|e| e.to_string())?;
    let gguf = parse(mapping.as_bytes(), ReadOptions::default()).map_err(|e| e.to_string())?;
    let mut state = 0x726f_6e69_6e51_344bu64;
    let mut samples = 0usize;
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;

    for tensor in gguf.tensors.iter().filter(|t| t.ggml_type == 12) {
        let data = gguf.tensor_bytes(&mapping, tensor).map_err(|e| e.to_string())?;
        let blocks = data.len() / 144;
        if blocks == 0 { return Err(format!("empty Q4_K tensor: {}", tensor.name)); }
        let indices = [0, blocks / 2, blocks - 1];
        for &index in &indices {
            let start = index * 144;
            let x = block_from_bytes(&data[start..start + 144])?;
            for _ in 0..4 {
                let mut y = BlockQ8K { d: 0.015625, qs: [0; 256], bsums: [0; 16] };
                for q in &mut y.qs {
                    *q = ((next(&mut state) % 255) as i16 - 127) as i8;
                }
                for group in 0..16 {
                    let sum: i32 = y.qs[group * 16..group * 16 + 16]
                        .iter().map(|&v| i32::from(v)).sum();
                    y.bsums[group] = sum as i16;
                }
                let expected = dot_q4k_q8k_ggml_reference(&x, &y);
                let actual = dot_q4k_q8k_scalar(&x, &y);
                let abs = (expected - actual).abs();
                let rel = abs / expected.abs().max(1.0e-20);
                max_abs = max_abs.max(abs);
                max_rel = max_rel.max(rel);
                let tolerance = 3.0e-5 * expected.abs().max(1.0);
                if !expected.is_finite() || !actual.is_finite() || abs > tolerance {
                    return Err(format!(
                        "differential mismatch tensor={} block={} expected={expected} actual={actual} abs={abs} tol={tolerance}",
                        tensor.name, index
                    ));
                }
                samples += 1;
            }
        }
    }

    let mut gemv_checked = false;
    let mut gemv_tensor_name = String::new();
    let mut gemv_max_abs = 0.0f32;
    let mut gemv_features = (0usize, 0usize);
    for tensor in gguf.tensors.iter().filter(|t| t.ggml_type == 12 && t.dimensions.len() == 2) {
        let k = usize::try_from(tensor.dimensions[0]).map_err(|_| "Q4_K GEMV K exceeds address space")?;
        if k == 0 || !k.is_multiple_of(256) { continue; }
        let data = gguf.tensor_bytes(&mapping, tensor).map_err(|e| e.to_string())?;
        let mut input = vec![0.0f32; k];
        for value in &mut input {
            *value = ((next(&mut state) as i32 as f32) / 2147483648.0) * 0.5;
        }
        let ronin = q4k_gemv_f32(data, &tensor.dimensions, &input)?;
        let ggml = q4k_gemv_ggml_reference(data, &tensor.dimensions, &input)?;
        for (row, (&actual, &expected)) in ronin.iter().zip(&ggml).enumerate() {
            let abs = (actual - expected).abs();
            let tolerance = 5.0e-5 * expected.abs().max(1.0);
            gemv_max_abs = gemv_max_abs.max(abs);
            if !actual.is_finite() || !expected.is_finite() || abs > tolerance {
                return Err(format!("Q4_K GEMV mismatch tensor={} row={} expected={} actual={} abs={} tol={}",
                    tensor.name, row, expected, actual, abs, tolerance));
            }
        }
        gemv_checked = true;
        gemv_tensor_name = tensor.name.clone();
        gemv_features = (k, ronin.len());

        // Export row zero and the exact activation vector for the compiled-GGML
        // paired kernel harness. The model remains mmap-backed; only one row is copied.
        fs::create_dir_all("artifacts").map_err(|e| e.to_string())?;
        let row_bytes = (k / 256) * 144;
        fs::write("artifacts/q4k-row0.bin", &data[..row_bytes]).map_err(|e| e.to_string())?;
        fs::write("artifacts/q4k-matrix.bin", data).map_err(|e| e.to_string())?;
        let mut input_bytes = Vec::with_capacity(input.len() * 4);
        for value in &input { input_bytes.extend_from_slice(&value.to_le_bytes()); }
        fs::write("artifacts/q4k-input.f32", input_bytes).map_err(|e| e.to_string())?;
        break;
    }
    if !gemv_checked {
        return Err("no eligible 2D Q4_K matrix found for GEMV differential".into());
    }

    println!("gguf_version={}", gguf.version);
    println!("q4k_tensor_count={}", gguf.tensors.iter().filter(|t| t.ggml_type == 12).count());
    println!("differential_samples={samples}");
    println!("max_absolute_error={max_abs:.9e}");
    println!("max_relative_error={max_rel:.9e}");
    println!("gemv_tensor={gemv_tensor_name}");
    println!("gemv_input_features={}", gemv_features.0);
    println!("gemv_output_features={}", gemv_features.1);
    println!("gemv_max_absolute_error={gemv_max_abs:.9e}");
    println!("reference=pinned_ggml_generic_q4_K_q8_K_756aea708a097e27c1aa437c4f1a2059c592ab8a");
    println!("status=PASS");
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args();
    let program = args.next().unwrap_or_else(|| "ronin-q4k-diff".into());
    let Some(path) = args.next() else {
        eprintln!("usage: {program} MODEL.gguf");
        return ExitCode::from(64);
    };
    if args.next().is_some() {
        eprintln!("usage: {program} MODEL.gguf");
        return ExitCode::from(64);
    }
    match check(&path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Q4_K differential audit failed: {error}");
            ExitCode::FAILURE
        }
    }
}
