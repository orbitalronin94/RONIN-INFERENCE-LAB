//! Single-token Qwen3.5 Gated DeltaNet decoder block.
//!
//! Implements the recurrent-attention path plus residual, post-attention RMSNorm,
//! dense SwiGLU FFN and final residual. Full-attention layers are handled by a
//! separate path and are intentionally rejected here.

use crate::gated_delta_net::{gated_delta_net_sequence, GatedDeltaNetShape};
use crate::ops::{gated_rms_norm, gdn_l2_norm, residual_add, rms_norm, sigmoid, silu, softplus, swiglu};
use crate::q4k::q4k_gemv_f32;
use crate::q8_0::q8_0_gemv_f32;
use crate::qwen35_config::Qwen35Config;
use crate::qwen35_state::Qwen35SequenceState;
use crate::qwen35_tensors::Qwen35TensorStore;

pub fn forward_recurrent_layer_token(
    store: &Qwen35TensorStore<'_>,
    state: &mut Qwen35SequenceState,
    config: &Qwen35Config,
    layer_index: usize,
    hidden: &[f32],
) -> Result<Vec<f32>, String> {
    if layer_index >= config.block_count || !config.recurrent_layers[layer_index] {
        return Err(format!("Qwen3.5 layer {layer_index} is not a recurrent layer"));
    }
    if hidden.len() != config.embedding_length {
        return Err(format!(
            "Qwen3.5 hidden length {} does not match embedding length {}",
            hidden.len(), config.embedding_length
        ));
    }
    if hidden.iter().any(|value| !value.is_finite()) {
        return Err("Qwen3.5 recurrent layer input contains non-finite values".into());
    }

    let epsilon = 1.0e-6f32;
    let attn_norm_weight = read_f32_vector(store, &format!("blk.{layer_index}.attn_norm.weight"))?;
    let normalized_input = rms_norm(hidden, &attn_norm_weight, epsilon)?;

    let qkv = project(store, &format!("blk.{layer_index}.attn_qkv.weight"), &normalized_input)?;
    let z = project(store, &format!("blk.{layer_index}.attn_gate.weight"), &normalized_input)?;
    let alpha = project(store, &format!("blk.{layer_index}.ssm_alpha.weight"), &normalized_input)?;
    let beta_logits = project(store, &format!("blk.{layer_index}.ssm_beta.weight"), &normalized_input)?;

    let key_dim = config.ssm_state_size;
    let key_heads = config.ssm_group_count;
    let value_heads = config.ssm_time_step_rank;
    if !config.ssm_inner_size.is_multiple_of(value_heads) {
        return Err("Qwen3.5 SSM inner size must be divisible by value-head count".into());
    }
    let value_dim = config.ssm_inner_size / value_heads;
    if value_dim != key_dim {
        return Err(format!("Qwen3.5 GDN key/value head dimensions differ: {key_dim} vs {value_dim}"));
    }
    let key_width = key_heads.checked_mul(key_dim)
        .ok_or_else(|| "Qwen3.5 recurrent key width overflow".to_string())?;
    let value_width = value_heads.checked_mul(value_dim)
        .ok_or_else(|| "Qwen3.5 recurrent value width overflow".to_string())?;
    let expected_qkv = key_width.checked_mul(2)
        .and_then(|value| value.checked_add(value_width))
        .ok_or_else(|| "Qwen3.5 recurrent QKV width overflow".to_string())?;
    if qkv.len() != expected_qkv || z.len() != value_width
        || alpha.len() != value_heads || beta_logits.len() != value_heads {
        return Err(format!(
            "Qwen3.5 recurrent projection shape mismatch: qkv {}, z {}, alpha {}, beta {}, expected {}, {}, {}, {}",
            qkv.len(), z.len(), alpha.len(), beta_logits.len(),
            expected_qkv, value_width, value_heads, value_heads
        ));
    }

    let dt_bias = read_f32_vector(store, &format!("blk.{layer_index}.ssm_dt.bias"))?;
    let a_parameter = read_f32_vector(store, &format!("blk.{layer_index}.ssm_a"))?;
    if dt_bias.len() != value_heads || a_parameter.len() != value_heads {
        return Err("Qwen3.5 SSM dt/A parameter shape mismatch".into());
    }
    let gate: Vec<f32> = alpha.iter().zip(&dt_bias).zip(&a_parameter)
        .map(|((&alpha_value, &bias), &a)| softplus(alpha_value + bias) * a)
        .collect();
    let beta: Vec<f32> = beta_logits.iter().map(|&value| sigmoid(value)).collect();

    let conv_weights = read_f32_vector(store, &format!("blk.{layer_index}.ssm_conv1d.weight"))?;
    let conv_channels = expected_qkv;
    let mut conv_history = {
        let layer_state = state.recurrent_layer_mut(layer_index)?;
        layer_state.conv_history.clone()
    };
    let conv_raw = crate::ssm_conv::ssm_conv_sequence(
        &mut conv_history,
        &qkv,
        &conv_weights,
        conv_channels,
        config.ssm_conv_kernel,
        1,
    )?;
    {
        let layer_state = state.recurrent_layer_mut(layer_index)?;
        layer_state.conv_history.copy_from_slice(&conv_history);
    }
    let conv_output: Vec<f32> = conv_raw.iter().map(|&value| silu(value)).collect();

    let q_raw = &conv_output[..key_width];
    let k_raw = &conv_output[key_width..key_width * 2];
    let v = &conv_output[key_width * 2..];
    let mut query = vec![0.0f32; key_width];
    let mut key = vec![0.0f32; key_width];
    for head in 0..key_heads {
        let start = head * key_dim;
        let end = start + key_dim;
        query[start..end].copy_from_slice(&gdn_l2_norm(&q_raw[start..end], epsilon)?);
        key[start..end].copy_from_slice(&gdn_l2_norm(&k_raw[start..end], epsilon)?);
    }

    let mut gdn_output = {
        let layer_state = state.recurrent_layer_mut(layer_index)?;
        gated_delta_net_sequence(
            &query,
            &key,
            v,
            &gate,
            &beta,
            &mut layer_state.matrix_state,
            GatedDeltaNetShape {
                tokens: 1,
                key_heads,
                value_heads,
                dim: key_dim,
                gate_width: 1,
            },
        )?
    };

    let ssm_norm_weight = read_f32_vector(store, &format!("blk.{layer_index}.ssm_norm.weight"))?;
    if ssm_norm_weight.len() != value_dim {
        return Err("Qwen3.5 SSM output norm weight shape mismatch".into());
    }
    for head in 0..value_heads {
        let start = head * value_dim;
        let end = start + value_dim;
        let normalized = gated_rms_norm(
            &gdn_output[start..end],
            &ssm_norm_weight,
            &z[start..end],
            epsilon,
        )?;
        gdn_output[start..end].copy_from_slice(&normalized);
    }

    let linear_output = project(store, &format!("blk.{layer_index}.ssm_out.weight"), &gdn_output)?;
    if linear_output.len() != config.embedding_length {
        return Err("Qwen3.5 recurrent output projection shape mismatch".into());
    }
    let attention_residual = residual_add(hidden, &linear_output)?;

    let post_norm_weight = read_f32_vector(store, &format!("blk.{layer_index}.post_attention_norm.weight"))?;
    let post_norm = rms_norm(&attention_residual, &post_norm_weight, epsilon)?;
    let ffn_gate = project(store, &format!("blk.{layer_index}.ffn_gate.weight"), &post_norm)?;
    let ffn_up = project(store, &format!("blk.{layer_index}.ffn_up.weight"), &post_norm)?;
    let ffn_hidden = swiglu(&ffn_gate, &ffn_up)?;
    let ffn_output = project(store, &format!("blk.{layer_index}.ffn_down.weight"), &ffn_hidden)?;
    let output = residual_add(&attention_residual, &ffn_output)?;
    if output.iter().any(|value| !value.is_finite()) {
        return Err(format!("Qwen3.5 recurrent layer {layer_index} produced non-finite output"));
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
    Ok(tensor.bytes().chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}
