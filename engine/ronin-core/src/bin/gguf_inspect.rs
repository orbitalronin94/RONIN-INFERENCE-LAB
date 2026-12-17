use ronin_core::gguf::{GgufFile, MappedFile, ReadOptions};
use std::collections::BTreeMap;
use std::env;
use std::process::ExitCode;

fn inspect(path: &str) -> Result<(), String> {
    let mapping = MappedFile::open(path).map_err(|e| e.to_string())?;
    let parsed: GgufFile = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|e| e.to_string())?;

    let mut type_counts = BTreeMap::<u32, usize>::new();
    let mut q4k_tensors = 0usize;
    let mut total_tensor_bytes = 0u64;
    let mut mapped_q4k_bytes = 0u64;
    for tensor in &parsed.tensors {
        *type_counts.entry(tensor.ggml_type).or_default() += 1;
        total_tensor_bytes = total_tensor_bytes.checked_add(tensor.bytes)
            .ok_or_else(|| "total tensor byte count overflow".to_string())?;
        let view = parsed.tensor_bytes(&mapping, tensor).map_err(|e| e.to_string())?;
        if view.len() as u64 != tensor.bytes {
            return Err(format!("tensor view length mismatch: {}", tensor.name));
        }
        if tensor.ggml_type == 12 {
            q4k_tensors += 1;
            mapped_q4k_bytes = mapped_q4k_bytes.checked_add(view.len() as u64)
                .ok_or_else(|| "Q4_K byte count overflow".to_string())?;
        }
    }

    println!("gguf_version={}", parsed.version);
    println!("file_bytes={}", parsed.file_size);
    println!("data_offset={}", parsed.data_offset);
    println!("alignment={}", parsed.alignment);
    println!("metadata_entries={}", parsed.metadata.len());
    for (key, value) in &parsed.metadata {
        println!("metadata.{key}={value:?}");
    }
    println!("tensor_count={}", parsed.tensors.len());
    for tensor in &parsed.tensors {
        println!("tensor.{} dims={:?} ggml_type={} offset={} bytes={}",
            tensor.name, tensor.dimensions, tensor.ggml_type, tensor.offset, tensor.bytes);
    }
    println!("total_tensor_bytes={total_tensor_bytes}");
    println!("q4k_tensor_count={q4k_tensors}");
    println!("q4k_payload_bytes={mapped_q4k_bytes}");
    for (ty, count) in type_counts {
        println!("ggml_type_{ty}_tensor_count={count}");
    }
    println!("status=PASS");
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args();
    let program = args.next().unwrap_or_else(|| "ronin-gguf-inspect".into());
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
            eprintln!("GGUF audit failed: {error}");
            ExitCode::FAILURE
        }
    }
}
