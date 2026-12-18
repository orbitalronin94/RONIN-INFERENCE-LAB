use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn read_f32(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() { return Err(format!("{} has trailing bytes", path.display())); }
    Ok(chunks.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect())
}

fn compare(reference_dir: &str, ronin_dir: &str) -> Result<(), String> {
    let mut files: Vec<PathBuf> = fs::read_dir(reference_dir)
        .map_err(|error| format!("cannot list oracle traces: {error}"))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "f32"))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err("oracle stage capture produced no .f32 files".into());
    }
    let mut matched = 0usize;
    let mut failures = Vec::new();
    for reference_path in files {
        let name = reference_path.file_name().ok_or("oracle trace has no filename")?;
        let ronin_path = Path::new(ronin_dir).join(name);
        if !ronin_path.is_file() {
            println!("stage={} status=MISSING_RONIN", name.to_string_lossy());
            failures.push(format!("missing Ronin stage {}", name.to_string_lossy()));
            continue;
        }
        let reference = read_f32(&reference_path)?;
        let actual = read_f32(&ronin_path)?;
        if reference.len() != actual.len() {
            println!("stage={} status=SHAPE_MISMATCH oracle={} ronin={}", name.to_string_lossy(), reference.len(), actual.len());
            failures.push(format!("shape mismatch {}", name.to_string_lossy()));
            continue;
        }
        let mut max_abs = 0.0f32;
        let mut sum_squared = 0.0f64;
        for (&a, &b) in actual.iter().zip(&reference) {
            let error = (a - b).abs();
            max_abs = max_abs.max(error);
            sum_squared += f64::from(error) * f64::from(error);
        }
        let rmse = (sum_squared / actual.len().max(1) as f64).sqrt();
        println!("stage={} elements={} max_abs={:.9e} rmse={:.9e}", name.to_string_lossy(), actual.len(), max_abs, rmse);
        if !max_abs.is_finite() || !rmse.is_finite() || max_abs > 1.0e-3 || rmse > 2.0e-4 {
            failures.push(format!(
                "stage {} exceeds parity tolerance: max_abs={max_abs:.9e}, rmse={rmse:.9e}",
                name.to_string_lossy()
            ));
        } else {
            matched += 1;
        }
    }
    println!("stage_trace_matched={matched}");
    if !failures.is_empty() {
        return Err(failures.join("; "));
    }
    println!("stage_trace_diff=PASS");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: stage_trace_diff LLAMA_TRACE_DIR RONIN_TRACE_DIR");
        return ExitCode::from(64);
    }
    match compare(&args[1], &args[2]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("stage trace differential failed: {error}");
            ExitCode::FAILURE
        }
    }
}
