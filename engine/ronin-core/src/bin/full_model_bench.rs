use ronin_core::gguf::{MappedFile, ReadOptions};
use ronin_core::qwen35_config::Qwen35Config;
use ronin_core::qwen35_model::forward_first_token;
use ronin_core::qwen35_state::Qwen35SequenceState;
use ronin_core::qwen35_tensors::Qwen35TensorStore;
use std::env;
use std::fs;
use std::time::Instant;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let index = ((sorted.len() - 1) as f64 * p).ceil() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        return Err("usage: full_model_bench MODEL.gguf TOKEN_ID.txt".into());
    }
    let token_id: u32 = fs::read_to_string(&args[2])
        .map_err(|e| e.to_string())?.trim().parse()
        .map_err(|e| format!("invalid token id: {e}"))?;
    let load_start = Instant::now();
    let mapping = MappedFile::open(&args[1]).map_err(|e| e.to_string())?;
    let gguf = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|e| e.to_string())?;
    let config = Qwen35Config::from_gguf(&gguf)?;
    let store = Qwen35TensorStore::new(&gguf, &mapping)?;
    let mut state = Qwen35SequenceState::new(&config, 8)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    for _ in 0..3 {
        state.reset();
        let _ = forward_first_token(&store, &mut state, &config, token_id)?;
    }
    ronin_core::profile::reset();
    let mut samples = Vec::with_capacity(15);
    let mut last_token = 0u32;
    for _ in 0..15 {
        state.reset();
        let start = Instant::now();
        let output = forward_first_token(&store, &mut state, &config, token_id)?;
        samples.push(start.elapsed().as_secs_f64() * 1000.0);
        last_token = output.next_token_id;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let median = percentile(&samples, 0.50);
    println!("engine=ronin-native");
    println!("scope=full_model_single_token_forward");
    println!("warmup_iterations=3");
    println!("measured_iterations=15");
    println!("model_load_ms_excluded={load_ms:.3}");
    println!("median_ms={median:.3}");
    println!("p90_ms={:.3}", percentile(&samples, 0.90));
    println!("tokens_per_second={:.4}", 1000.0 / median);
    println!("greedy_next_token_id={last_token}");
    println!("status=PASS");
    ronin_core::profile::dump();
    Ok(())
}
