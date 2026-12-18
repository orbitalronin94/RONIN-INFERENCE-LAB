//! Single-token Qwen3.5 full-attention decoder block.
//!
//! The initial implementation is deliberately scoped to position zero, where
//! MRoPE is the identity and the causal attention window contains one token.
//! This is enough to validate the full block against a real llama.cpp decode;
//! multi-token RoPE/KV reads are a later extension.

use crate::ops::{residual_add, rms_norm, sigmoid, swiglu};
use crate::q4k::{f32_to_fp16, fp16_to_f32, q4k_gemv_f32};
use crate::q8_0::q8_0_gemv_f32;
use crate::qwen35_config::Qwen35Config;
use crate::qwen35_state::Qwen35SequenceState;
use crate::qwen35_tensors::Qwen35TensorStore;

pub fn forward_full_attention_layer_token(
    store: &Qwen35TensorStore<'_>,
    state: &mut Qwen35SequenceState,
    config: &Qwen35Config,
    layer_index: usize,
    hidden: &[f32],
) -> Result<Vec<f32>, String> {
    forward_full_attention_layer_token_trace(store, state, config, layer_index, hidden, |_, _| {})
}

/// Executes a full-attention block and exposes named intermediate tensors.
pub fn forward_full_attention_layer_token_trace<F>(
    store: &Qwen35TensorStore<'_>,
    state: &mut Qwen35SequenceState,
    config: &Qwen35Config,
    layer_index: usize,
    hidden: &[f32],
    mut trace: F,
) -> Result<Vec<f32>, String>
where
    F: FnMut(&str, &[f32]),
{
    if layer_index >= config.block_count || config.recurrent_layers[layer_index] {
        return Err(format!("Qwen3.5 layer {layer_index} is not a full-attention layer"));
    }
    if state.position != 0 {
        return Err("Qwen3.5 full-attention block currently supports position zero only".into());
    }
    if hidden.len() != config.embedding_length {
        return Err(format!(
            "Qwen3.5 hidden length {} does not match embedding length {}",
            hidden.len(), config.embedding_length
        ));
    }
    if config.attention_key_length != config.attention_value_length {
        return Err("Qwen3.5 full-attention Q/K and V head dimensions must match".into());
    }
    if !config.attention_head_count.is_multiple_of(config.attention_head_count_kv) {
        return Err("Qwen3.5 query-head count must be divisible by KV-head count".into());
    }
    if hidden.iter().any(|value| !value.is_finite()) {
        return Err("Qwen3.5 full-attention input contains non-finite values".into());
    }

    let epsilon = config.rms_norm_epsilon;
    let heads = config.attention_head_count;
    let kv_heads = config.attention_head_count_kv;
    let head_dim = config.attention_key_length;
    let group_size = heads / kv_heads;
    let q_width = heads.checked_mul(head_dim)
        .ok_or_else(|| "Qwen3.5 query width overflow".to_string())?;
    let kv_width = kv_heads.checked_mul(head_dim)
        .ok_or_else(|| "Qwen3.5 KV width overflow".to_string())?;

    let attn_norm_weight = read_f32_vector(store, &format!("blk.{layer_index}.attn_norm.weight"))?;
    let normalized_input = rms_norm(hidden, &attn_norm_weight, epsilon)?;
    trace("attn_norm", &normalized_input);
    let qg = project(store, &format!("blk.{layer_index}.attn_q.weight"), &normalized_input)?;
    let key_raw = project(store, &format!("blk.{layer_index}.attn_k.weight"), &normalized_input)?;
    let value = project(store, &format!("blk.{layer_index}.attn_v.weight"), &normalized_input)?;
    trace("attn_qg", &qg);
    trace("attn_k_raw", &key_raw);
    trace("attn_v", &value);
    if qg.len() != q_width * 2 || key_raw.len() != kv_width || value.len() != kv_width {
        return Err(format!(
            "Qwen3.5 full-attention projection shape mismatch: QG {}, K {}, V {}, expected {}, {}, {}",
            qg.len(), key_raw.len(), value.len(), q_width * 2, kv_width, kv_width
        ));
    }

    let q_norm_weight = read_f32_vector(store, &format!("blk.{layer_index}.attn_q_norm.weight"))?;
    let k_norm_weight = read_f32_vector(store, &format!("blk.{layer_index}.attn_k_norm.weight"))?;
    if q_norm_weight.len() != head_dim || k_norm_weight.len() != head_dim {
        return Err("Qwen3.5 full-attention Q/K norm shape mismatch".into());
    }
    let (query_raw, gate) = split_qg_projection(&qg, heads, head_dim)?;
    trace("attn_query_raw", &query_raw);
    trace("attn_gate", &gate);
    let mut query = vec![0.0f32; q_width];
    for head in 0..heads {
        let start = head * head_dim;
        let end = start + head_dim;
        query[start..end].copy_from_slice(&rms_norm(
            &query_raw[start..end], &q_norm_weight, epsilon,
        )?);
    }
    let mut key = vec![0.0f32; kv_width];
    for head in 0..kv_heads {
        let start = head * head_dim;
        let end = start + head_dim;
        key[start..end].copy_from_slice(&rms_norm(&key_raw[start..end], &k_norm_weight, epsilon)?);
    }

    trace("attn_query", &query);
    trace("attn_key", &key);

    // The pinned llama.cpp CPU context uses F16 K/V cache by default. Keep
    // the sequence-state backing buffers as F32, but round-trip through IEEE
    // binary16 before storing and consuming this token's cache entries.
    let key_cache: Vec<f32> = key.iter().map(|&value| fp16_to_f32(f32_to_fp16(value))).collect();
    let value_cache: Vec<f32> = value.iter().map(|&value| fp16_to_f32(f32_to_fp16(value))).collect();

    // At position zero MRoPE has zero phase, so the normalized Q/K vectors
    // are already the rotated vectors used by the one-token attention graph.
    state.append_attention_kv(layer_index, &key_cache, &value_cache, config)?;

    let mut context = vec![0.0f32; q_width];
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    for head in 0..heads {
        let kv_head = head / group_size;
        let q_start = head * head_dim;
        let kv_start = kv_head * head_dim;
        let mut score = 0.0f32;
        for dimension in 0..head_dim {
            score += query[q_start + dimension] * key_cache[kv_start + dimension];
        }
        score *= scale;
        if !score.is_finite() {
            return Err(format!("Qwen3.5 attention score is non-finite at head {head}"));
        }
        // There is exactly one causal key at position zero, so softmax(score)=1.
        let gate_start = q_start;
        for dimension in 0..head_dim {
            context[q_start + dimension] =
                value_cache[kv_start + dimension] * sigmoid(gate[gate_start + dimension]);
        }
    }

    trace("attn_context", &context);
    let attention_output = project(store, &format!("blk.{layer_index}.attn_output.weight"), &context)?;
    trace("attn_output", &attention_output);
    if attention_output.len() != config.embedding_length {
        return Err("Qwen3.5 full-attention output projection shape mismatch".into());
    }
    let attention_residual = residual_add(hidden, &attention_output)?;
    trace("attn_residual", &attention_residual);

    let post_norm_weight = read_f32_vector(store, &format!("blk.{layer_index}.post_attention_norm.weight"))?;
    let post_norm = rms_norm(&attention_residual, &post_norm_weight, epsilon)?;
    trace("post_attention_norm", &post_norm);
    let ffn_gate = project(store, &format!("blk.{layer_index}.ffn_gate.weight"), &post_norm)?;
    let ffn_up = project(store, &format!("blk.{layer_index}.ffn_up.weight"), &post_norm)?;
    trace("ffn_gate", &ffn_gate);
    trace("ffn_up", &ffn_up);
    let ffn_hidden = swiglu(&ffn_gate, &ffn_up)?;
    trace("ffn_swiglu", &ffn_hidden);
    let ffn_output = project(store, &format!("blk.{layer_index}.ffn_down.weight"), &ffn_hidden)?;
    trace("ffn_out", &ffn_output);
    let output = residual_add(&attention_residual, &ffn_output)?;
    trace("post_ffn", &output);
    if output.iter().any(|value| !value.is_finite()) {
        return Err(format!("Qwen3.5 full-attention layer {layer_index} produced non-finite output"));
    }
    Ok(output)
}

fn project(
    store: &Qwen35TensorStore<'_>,
    name: &str,
    input: &[f32],
) -> Result<Vec<f32>, String> {
    let tensor = store.tensor(name)?;
    match tensor.ggml_type() {
        8 => q8_0_gemv_f32(tensor.bytes(), tensor.dimensions(), input)
            .map_err(|error| format!("Q8_0 projection {name} failed: {error}")),
        12 => q4k_gemv_f32(tensor.bytes(), tensor.dimensions(), input)
            .map_err(|error| format!("Q4_K projection {name} failed: {error}")),
        kind => Err(format!("unsupported projection type {kind} for {name}")),
    }
}

fn read_f32_vector(store: &Qwen35TensorStore<'_>, name: &str) -> Result<Vec<f32>, String> {
    let tensor = store.tensor(name)?;
    if tensor.ggml_type() != 0 {
        return Err(format!("tensor {name} must be F32, got GGML type {}", tensor.ggml_type()));
    }
    let element_count = tensor.dimensions().iter().try_fold(1usize, |product, &dimension| {
        let dimension = usize::try_from(dimension)
            .map_err(|_| format!("tensor {name} dimension exceeds usize"))?;
        product.checked_mul(dimension)
            .ok_or_else(|| format!("tensor {name} element count overflow"))
    })?;
    let expected_bytes = element_count.checked_mul(4)
        .ok_or_else(|| format!("tensor {name} byte count overflow"))?;
    if tensor.byte_len() != expected_bytes {
        return Err(format!("tensor {name} F32 byte length mismatch"));
    }
    Ok(tensor.bytes().as_chunks::<4>().0.iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

fn split_qg_projection(
    qg: &[f32],
    heads: usize,
    head_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let width = heads.checked_mul(head_dim)
        .ok_or_else(|| "Qwen3.5 QG width overflow".to_string())?;
    if qg.len() != width.checked_mul(2).ok_or("Qwen3.5 QG projection size overflow")? {
        return Err("Qwen3.5 joint QG projection length mismatch".into());
    }
    let mut query = Vec::with_capacity(width);
    let mut gate = Vec::with_capacity(width);
    for head in 0..heads {
        let start = head * head_dim * 2;
        query.extend_from_slice(&qg[start..start + head_dim]);
        gate.extend_from_slice(&qg[start + head_dim..start + head_dim * 2]);
    }
    Ok((query, gate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_joint_qg_projection_per_head_not_as_global_halves() {
        let qg = [1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0];
        let (query, gate) = split_qg_projection(&qg, 2, 2).unwrap();
        assert_eq!(query, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(gate, vec![10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn rejects_invalid_joint_qg_projection_length() {
        assert!(split_qg_projection(&[1.0, 2.0], 2, 2).unwrap_err().contains("length"));
    }
}
