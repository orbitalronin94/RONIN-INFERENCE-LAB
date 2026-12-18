//! Opt-in low-overhead timing counters for the native Qwen3.5 forward path.
//! Enabled only when RONIN_PROFILE=1; disabled benchmarks avoid Instant calls.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub const Q4K_QUANTIZE: usize = 0;
pub const Q4K_KERNEL: usize = 1;
pub const Q4K_PARALLEL_WALL: usize = 2;
pub const Q8_QUANTIZE: usize = 3;
pub const Q8_KERNEL: usize = 4;
pub const LAYER_ATTENTION: usize = 5;
pub const LAYER_RECURRENT: usize = 6;
pub const EMBEDDING: usize = 7;
pub const OUTPUT_NORM: usize = 8;
pub const LM_HEAD: usize = 9;
pub const RMS_NORM: usize = 10;
pub const SWIGLU: usize = 11;
pub const GDN: usize = 12;
pub const SSM_CONV: usize = 13;

const LABELS: [&str; 14] = [
    "q4k_quantize", "q4k_kernel", "q4k_parallel_wall",
    "q8_0_quantize", "q8_0_kernel",
    "layer_attention", "layer_recurrent", "embedding",
    "output_norm", "lm_head", "rms_norm", "swiglu",
    "gated_delta_net", "ssm_conv",
];
static COUNTS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
static NANOS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
static ENABLED: OnceLock<bool> = OnceLock::new();

#[inline]
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var("RONIN_PROFILE").map(|v| v == "1").unwrap_or(false))
}

#[inline]
pub fn record(category: usize, elapsed: Duration) {
    if !enabled() || category >= LABELS.len() { return; }
    COUNTS[category].fetch_add(1, Ordering::Relaxed);
    NANOS[category].fetch_add(elapsed.as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
}

pub fn reset() {
    if !enabled() { return; }
    for value in &COUNTS { value.store(0, Ordering::Relaxed); }
    for value in &NANOS { value.store(0, Ordering::Relaxed); }
}

pub fn dump() {
    if !enabled() { return; }
    for (index, label) in LABELS.iter().enumerate() {
        let calls = COUNTS[index].load(Ordering::Relaxed);
        let nanos = NANOS[index].load(Ordering::Relaxed);
        if calls == 0 { continue; }
        let total_ms = nanos as f64 / 1_000_000.0;
        let mean_us = nanos as f64 / calls as f64 / 1_000.0;
        println!("RONIN_PROFILE|category={label}|calls={calls}|total_ms={total_ms:.3}|mean_us={mean_us:.3}");
    }
}
