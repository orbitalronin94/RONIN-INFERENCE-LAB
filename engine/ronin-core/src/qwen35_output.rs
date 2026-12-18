//! Qwen3.5 token embeddings and tied output head.
//!
//! The pinned Qwen3.5-4B GGUF has no separate output.weight tensor: llama.cpp
//! ties the LM head to token_embd.weight. This module follows that contract.

use crate::ops::rms_norm;
use crate::q4k::{q4k_dequantize_row, q4k_gemv_f32};
use crate::qwen35_config::Qwen35Config;
use crate::qwen35_tensors::Qwen35TensorStore;

/// Fetch one token embedding by dequantizing its Q4_K row.
pub fn token_embedding(
    store: &Qwen35TensorStore<'_>,
    config: &Qwen35Config,
    token_id: u32,
) -> Result<Vec<f32>, String> {
    let token_id = usize::try_from(token_id)
        .map_err(|_| "token ID exceeds address space".to_string())?;
    if token_id >= config.vocab_size {
        return Err(format!("token ID {token_id} is outside vocabulary size {}", config.vocab_size));
    }
    let embedding = store.tensor("token_embd.weight")?;
    if embedding.ggml_type() != 12 {
        return Err(format!("Qwen3.5 token embedding must be Q4_K, got {}", embedding.ggml_type()));
    }
    if embedding.dimensions() != [config.embedding_length as u64, config.vocab_size as u64] {
        return Err(format!("Qwen3.5 token embedding shape mismatch: {:?}", embedding.dimensions()));
    }
    q4k_dequantize_row(embedding.bytes(), embedding.dimensions(), token_id)
        .map_err(|error| format!("Qwen3.5 token embedding lookup failed: {error}"))
}

/// Apply the model's final RMSNorm and return the exact hidden vector consumed by the LM head.
pub fn output_normalized_hidden(
    store: &Qwen35TensorStore<'_>,
    config: &Qwen35Config,
    hidden: &[f32],
) -> Result<Vec<f32>, String> {
    if hidden.len() != config.embedding_length {
        return Err(format!(
            "Qwen3.5 output hidden length {} does not match embedding length {}",
            hidden.len(), config.embedding_length
        ));
    }
    if hidden.iter().any(|value| !value.is_finite()) {
        return Err("Qwen3.5 output hidden state contains non-finite values".into());
    }
    let norm = store.tensor("output_norm.weight")?;
    if norm.ggml_type() != 0 || norm.dimensions() != [config.embedding_length as u64] {
        return Err("Qwen3.5 output_norm.weight must be an F32 hidden-size vector".into());
    }
    let expected_bytes = config.embedding_length.checked_mul(4)
        .ok_or_else(|| "Qwen3.5 output norm byte count overflow".to_string())?;
    if norm.byte_len() != expected_bytes {
        return Err("Qwen3.5 output norm byte length mismatch".into());
    }
    let weight: Vec<f32> = norm.bytes().as_chunks::<4>().0.iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    rms_norm(hidden, &weight, config.rms_norm_epsilon)
}

/// Apply the tied Q4_K token-embedding matrix to an already normalized hidden vector.
pub fn output_logits_from_normalized(
    store: &Qwen35TensorStore<'_>,
    config: &Qwen35Config,
    normalized: &[f32],
) -> Result<Vec<f32>, String> {
    if normalized.len() != config.embedding_length {
        return Err(format!(
            "Qwen3.5 normalized output length {} does not match embedding length {}",
            normalized.len(), config.embedding_length
        ));
    }
    if normalized.iter().any(|value| !value.is_finite()) {
        return Err("Qwen3.5 normalized output contains non-finite values".into());
    }
    let embedding = store.tensor("token_embd.weight")?;
    if embedding.ggml_type() != 12 {
        return Err(format!("Qwen3.5 tied output matrix must be Q4_K, got {}", embedding.ggml_type()));
    }
    q4k_gemv_f32(embedding.bytes(), embedding.dimensions(), normalized)
        .map_err(|error| format!("Qwen3.5 tied output projection failed: {error}"))
}

/// Apply final RMSNorm and the tied Q4_K token-embedding matrix to obtain logits.
pub fn output_logits(
    store: &Qwen35TensorStore<'_>,
    config: &Qwen35Config,
    hidden: &[f32],
) -> Result<Vec<f32>, String> {
    let normalized = output_normalized_hidden(store, config, hidden)?;
    output_logits_from_normalized(store, config, &normalized)
}

/// Deterministic greedy selection; ties resolve to the lowest token ID.
pub fn greedy_token(logits: &[f32]) -> Result<u32, String> {
    if logits.is_empty() {
        return Err("cannot sample from empty logits".into());
    }
    let mut best_index = 0usize;
    let mut best_value = logits[0];
    if !best_value.is_finite() {
        return Err("logits contain a non-finite value".into());
    }
    for (index, &value) in logits.iter().enumerate().skip(1) {
        if !value.is_finite() {
            return Err(format!("logits contain a non-finite value at index {index}"));
        }
        if value > best_value {
            best_index = index;
            best_value = value;
        }
    }
    u32::try_from(best_index).map_err(|_| "selected token ID exceeds u32".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_sampler_is_deterministic_and_rejects_non_finite_logits() {
        assert_eq!(greedy_token(&[1.0, 3.0, 3.0, -1.0]).unwrap(), 1);
        assert_eq!(greedy_token(&[-2.0, -1.0]).unwrap(), 1);
        assert!(greedy_token(&[]).is_err());
        assert!(greedy_token(&[0.0, f32::NAN]).unwrap_err().contains("non-finite"));
        assert!(greedy_token(&[f32::INFINITY]).is_err());
    }
}
