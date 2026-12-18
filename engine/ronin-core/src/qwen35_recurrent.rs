//! Single-token Qwen3.5 Gated DeltaNet decoder block.
//!
//! Implements the recurrent-attention path plus residual, post-attention RMSNorm,
//! dense SwiGLU FFN and final residual. Full-attention layers are handled by a
//! separate path and are intentionally rejected here.

use crate::gated_delta_net::{gated_delta_net_sequence, GatedDeltaNetShape};
use crate::ops::{gated_rms_norm, gdn_l2_norm, residual_add, rms_norm, sigmoid, silu, softplus, swiglu};
use crate::q4k::q4k_gemv_f32;
use crate::q8_0::{q8_0_gemv_prequantized, Q8_0Activations};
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
    forward_recurrent_layer_token_trace(store, state, config, layer_index, hidden, |_, _| {})
}

/// Executes a recurrent block and exposes named intermediate tensors for numerical diagnosis.
pub fn forward_recurrent_layer_token_trace<F>(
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

    let epsilon = config.rms_norm_epsilon;
    let attn_norm_weight = read_f32_vector(store, &format!("blk.{layer_index}.attn_norm.weight"))?;
    let normalized_input = rms_norm(hidden, &attn_norm_weight, epsilon)?;
    trace("attn_norm", &normalized_input);

    let shared_names = [
        format!("blk.{layer_index}.attn_qkv.weight"),
        format!("blk.{layer_index}.attn_gate.weight"),
        format!("blk.{layer_index}.ssm_alpha.weight"),
        format!("blk.{layer_index}.ssm_beta.weight"),
    ];
    let [qkv, z, alpha, beta_logits]: [Vec<f32>; 4] = project_many(
        store, &shared_names, &normalized_input,
    )?.try_into().map_err(|_| "recurrent shared projection count mismatch")?;
    trace("linear_attn_qkv_mixed", &qkv);
    trace("z", &z);
    trace("alpha", &alpha);
    trace("beta", &beta_logits);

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
    trace("gate", &gate);
    trace("beta_sigmoid", &beta);

    let conv_weights = read_f32_vector(store, &format!("blk.{layer_index}.ssm_conv1d.weight"))?;
    let conv_channels = expected_qkv;
    let conv_start = crate::profile::enabled().then(std::time::Instant::now);
    let conv_raw = {
        let layer_state = state.recurrent_layer_mut(layer_index)?;
        crate::ssm_conv::ssm_conv_sequence(
            &mut layer_state.conv_history,
            &qkv,
            &conv_weights,
            conv_channels,
            config.ssm_conv_kernel,
            1,
        )?
    };
    if let Some(start) = conv_start { crate::profile::record(crate::profile::SSM_CONV, start.elapsed()); }
    trace("conv_output_raw", &conv_raw);
    let conv_output: Vec<f32> = conv_raw.iter().map(|&value| silu(value)).collect();
    trace("conv_output_silu", &conv_output);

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

    trace("q_conv_predelta", &query);
    trace("k_conv_predelta", &key);
    trace("v_conv_predelta", v);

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

    trace("attn_output", &gdn_output);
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

    trace("final_output", &gdn_output);
    let linear_output = project(store, &format!("blk.{layer_index}.ssm_out.weight"), &gdn_output)?;
    trace("linear_attn_out", &linear_output);
    if linear_output.len() != config.embedding_length {
        return Err("Qwen3.5 recurrent output projection shape mismatch".into());
    }
    let attention_residual = residual_add(hidden, &linear_output)?;
    trace("attn_residual", &attention_residual);

    let post_norm_weight = read_f32_vector(store, &format!("blk.{layer_index}.post_attention_norm.weight"))?;
    let post_norm = rms_norm(&attention_residual, &post_norm_weight, epsilon)?;
    trace("attn_post_norm", &post_norm);
    let ffn_names = [
        format!("blk.{layer_index}.ffn_gate.weight"),
        format!("blk.{layer_index}.ffn_up.weight"),
    ];
    let [ffn_gate, ffn_up]: [Vec<f32>; 2] = project_many(
        store, &ffn_names, &post_norm,
    )?.try_into().map_err(|_| "recurrent FFN projection count mismatch")?;
    trace("ffn_gate", &ffn_gate);
    trace("ffn_up", &ffn_up);
    let ffn_hidden = swiglu(&ffn_gate, &ffn_up)?;
    trace("ffn_swiglu", &ffn_hidden);
    let ffn_output = project(store, &format!("blk.{layer_index}.ffn_down.weight"), &ffn_hidden)?;
    trace("ffn_out", &ffn_output);
    let output = residual_add(&attention_residual, &ffn_output)?;
    trace("post_ffn", &output);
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
    let names = [name.to_string()];
    let mut outputs = project_many(store, &names, input)?;
    outputs.pop().ok_or_else(|| format!("projection {name} returned no output"))
}

/// Quantize a shared input once when one or more sibling projections use Q8_0.
fn project_many(
    store: &Qwen35TensorStore<'_>,
    names: &[String],
    input: &[f32],
) -> Result<Vec<Vec<f32>>, String> {
    let mut tensors = Vec::with_capacity(names.len());
    let mut needs_q8 = false;
    for name in names {
        let tensor = store.tensor(name)?;
        needs_q8 |= tensor.ggml_type() == 8;
        tensors.push(tensor);
    }
    let activations = if needs_q8 {
        Some(Q8_0Activations::from_f32(input)
            .map_err(|error| format!("shared Q8_0 activation quantization failed: {error}"))?)
    } else {
        None
    };
    names.iter().zip(tensors).map(|(name, tensor)| {
        match tensor.ggml_type() {
            8 => {
                let shared = activations.as_ref()
                    .ok_or_else(|| "missing shared Q8_0 activation buffer".to_string())?;
                q8_0_gemv_prequantized(tensor.bytes(), tensor.dimensions(), shared)
                    .map_err(|error| format!("Q8_0 projection {name} failed: {error}"))
            },
            12 => q4k_gemv_f32(tensor.bytes(), tensor.dimensions(), input)
                .map_err(|error| format!("Q4_K projection {name} failed: {error}")),
            kind => Err(format!("unsupported projection type {kind} for {name}")),
        }
    }).collect()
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
