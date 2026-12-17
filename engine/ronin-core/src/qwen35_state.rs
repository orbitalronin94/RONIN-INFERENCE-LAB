//! Per-sequence recurrent and full-attention state for Qwen3.5.
//!
//! Shapes are derived from the validated GGUF configuration. This module owns
//! state buffers only; it does not yet execute a transformer layer.

use crate::qwen35_config::Qwen35Config;

#[derive(Debug)]
pub struct RecurrentLayerState {
    pub layer_index: usize,
    /// Gated DeltaNet state, value-head-major [value_heads, value_dim, key_dim].
    pub matrix_state: Vec<f32>,
    /// Causal convolution history, channel-major [channels, kernel_size - 1].
    pub conv_history: Vec<f32>,
}

#[derive(Debug)]
pub struct AttentionLayerState {
    pub layer_index: usize,
    /// KV cache is token-major [max_seq_len, kv_heads, key_dim].
    pub key_cache: Vec<f32>,
    /// KV cache is token-major [max_seq_len, kv_heads, value_dim].
    pub value_cache: Vec<f32>,
    pub cache_len: usize,
}

#[derive(Debug)]
pub struct Qwen35SequenceState {
    pub position: usize,
    pub max_seq_len: usize,
    pub recurrent_layers: Vec<RecurrentLayerState>,
    pub attention_layers: Vec<AttentionLayerState>,
    estimated_bytes: usize,
}

impl Qwen35SequenceState {
    pub fn new(config: &Qwen35Config, max_seq_len: usize) -> Result<Self, String> {
        if max_seq_len == 0 {
            return Err("Qwen3.5 sequence state requires max_seq_len > 0".into());
        }
        if max_seq_len > config.context_length {
            return Err(format!(
                "requested max_seq_len {max_seq_len} exceeds model context {}",
                config.context_length
            ));
        }
        if config.ssm_state_size == 0 || config.ssm_time_step_rank == 0 {
            return Err("Qwen3.5 recurrent dimensions must be positive".into());
        }
        if !config.ssm_inner_size.is_multiple_of(config.ssm_time_step_rank) {
            return Err("SSM inner size must be divisible by value-head count".into());
        }

        let value_heads = config.ssm_time_step_rank;
        let value_dim = config.ssm_inner_size / value_heads;
        let key_dim = config.ssm_state_size;
        let conv_channels = config.ssm_inner_size
            .checked_add(
                config.ssm_group_count.checked_mul(key_dim)
                    .and_then(|value| value.checked_mul(2))
                    .ok_or_else(|| "Qwen3.5 convolution channel count overflow".to_string())?
            )
            .ok_or_else(|| "Qwen3.5 convolution channel count overflow".to_string())?;
        let conv_history_len = config.ssm_conv_kernel.saturating_sub(1)
            .checked_mul(conv_channels)
            .ok_or_else(|| "Qwen3.5 convolution history size overflow".to_string())?;
        let matrix_state_len = value_heads.checked_mul(value_dim)
            .and_then(|value| value.checked_mul(key_dim))
            .ok_or_else(|| "Qwen3.5 recurrent matrix state size overflow".to_string())?;
        let key_cache_len = max_seq_len.checked_mul(config.attention_head_count_kv)
            .and_then(|value| value.checked_mul(config.attention_key_length))
            .ok_or_else(|| "Qwen3.5 key cache size overflow".to_string())?;
        let value_cache_len = max_seq_len.checked_mul(config.attention_head_count_kv)
            .and_then(|value| value.checked_mul(config.attention_value_length))
            .ok_or_else(|| "Qwen3.5 value cache size overflow".to_string())?;

        let mut recurrent_layers = Vec::new();
        let mut attention_layers = Vec::new();
        let mut total_floats = 0usize;

        for (layer_index, recurrent) in config.recurrent_layers.iter().copied().enumerate() {
            if recurrent {
                total_floats = total_floats.checked_add(matrix_state_len)
                    .and_then(|value| value.checked_add(conv_history_len))
                    .ok_or_else(|| "Qwen3.5 state float count overflow".to_string())?;
                recurrent_layers.push(RecurrentLayerState {
                    layer_index,
                    matrix_state: zeroed_f32(matrix_state_len)?,
                    conv_history: zeroed_f32(conv_history_len)?,
                });
            } else {
                total_floats = total_floats.checked_add(key_cache_len)
                    .and_then(|value| value.checked_add(value_cache_len))
                    .ok_or_else(|| "Qwen3.5 KV cache float count overflow".to_string())?;
                attention_layers.push(AttentionLayerState {
                    layer_index,
                    key_cache: zeroed_f32(key_cache_len)?,
                    value_cache: zeroed_f32(value_cache_len)?,
                    cache_len: 0,
                });
            }
        }

        let estimated_bytes = total_floats.checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "Qwen3.5 state byte size overflow".to_string())?;
        Ok(Self {
            position: 0,
            max_seq_len,
            recurrent_layers,
            attention_layers,
            estimated_bytes,
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        self.estimated_bytes
    }

    pub fn recurrent_layer_mut(&mut self, layer_index: usize) -> Result<&mut RecurrentLayerState, String> {
        self.recurrent_layers.iter_mut().find(|state| state.layer_index == layer_index)
            .ok_or_else(|| format!("Qwen3.5 layer {layer_index} is not recurrent"))
    }

    pub fn attention_layer_mut(&mut self, layer_index: usize) -> Result<&mut AttentionLayerState, String> {
        self.attention_layers.iter_mut().find(|state| state.layer_index == layer_index)
            .ok_or_else(|| format!("Qwen3.5 layer {layer_index} is not full attention"))
    }

    /// Append the K/V vectors for one token to a full-attention layer.
    pub fn append_attention_kv(
        &mut self,
        layer_index: usize,
        key: &[f32],
        value: &[f32],
        config: &Qwen35Config,
    ) -> Result<(), String> {
        let expected_key = config.attention_head_count_kv
            .checked_mul(config.attention_key_length)
            .ok_or_else(|| "Qwen3.5 key vector length overflow".to_string())?;
        let expected_value = config.attention_head_count_kv
            .checked_mul(config.attention_value_length)
            .ok_or_else(|| "Qwen3.5 value vector length overflow".to_string())?;
        if key.len() != expected_key || value.len() != expected_value {
            return Err(format!(
                "Qwen3.5 KV vector shape mismatch: key {}, value {}, expected key {}, value {}",
                key.len(), value.len(), expected_key, expected_value
            ));
        }
        let max_seq_len = self.max_seq_len;
        let position = self.position;
        let state = self.attention_layer_mut(layer_index)?;
        if state.cache_len >= max_seq_len {
            return Err(format!("Qwen3.5 KV cache is full at {} tokens", max_seq_len));
        }
        if state.cache_len != position {
            return Err(format!(
                "Qwen3.5 KV cache for layer {layer_index} is at {}, expected current position {}",
                state.cache_len, position
            ));
        }
        let key_start = state.cache_len * expected_key;
        let value_start = state.cache_len * expected_value;
        state.key_cache[key_start..key_start + expected_key].copy_from_slice(key);
        state.value_cache[value_start..value_start + expected_value].copy_from_slice(value);
        state.cache_len += 1;
        Ok(())
    }

    /// Commit the current token after every full-attention layer has appended K/V.
    pub fn commit_token(&mut self) -> Result<(), String> {
        let next_position = self.position.checked_add(1)
            .ok_or_else(|| "Qwen3.5 sequence position overflow".to_string())?;
        if next_position > self.max_seq_len {
            return Err(format!("Qwen3.5 sequence exceeded max_seq_len {}", self.max_seq_len));
        }
        for state in &self.attention_layers {
            if state.cache_len != next_position {
                return Err(format!(
                    "cannot commit token: attention layer {} cache length is {}, expected {}",
                    state.layer_index, state.cache_len, next_position
                ));
            }
        }
        self.position = next_position;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.position = 0;
        for state in &mut self.recurrent_layers {
            state.matrix_state.fill(0.0);
            state.conv_history.fill(0.0);
        }
        for state in &mut self.attention_layers {
            state.key_cache.fill(0.0);
            state.value_cache.fill(0.0);
            state.cache_len = 0;
        }
    }
}

fn zeroed_f32(len: usize) -> Result<Vec<f32>, String> {
    let mut values = Vec::new();
    values.try_reserve_exact(len)
        .map_err(|error| format!("cannot reserve {len} Qwen3.5 state floats: {error}"))?;
    values.resize(len, 0.0);
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Qwen35Config {
        Qwen35Config {
            block_count: 4,
            embedding_length: 2560,
            feed_forward_length: 9216,
            attention_head_count: 16,
            attention_head_count_kv: 4,
            attention_key_length: 256,
            attention_value_length: 256,
            context_length: 262144,
            rope_freq_base: 10_000_000.0,
            rms_norm_epsilon: 1.0e-6,
            rope_dimension_count: 64,
            rope_dimension_sections: vec![11, 11, 10, 0],
            ssm_inner_size: 4096,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 32,
            ssm_conv_kernel: 4,
            recurrent_layers: vec![true, true, true, false],
            vocab_size: 248320,
        }
    }

    #[test]
    fn allocates_hybrid_state_from_qwen35_shapes() {
        let state = Qwen35SequenceState::new(&config(), 8).unwrap();
        assert_eq!(state.recurrent_layers.len(), 3);
        assert_eq!(state.attention_layers.len(), 1);
        assert_eq!(state.recurrent_layers[0].matrix_state.len(), 32 * 128 * 128);
        assert_eq!(state.recurrent_layers[0].conv_history.len(), 3 * 8192);
        assert_eq!(state.attention_layers[0].key_cache.len(), 8 * 4 * 256);
        assert_eq!(state.attention_layers[0].value_cache.len(), 8 * 4 * 256);
        assert_eq!(state.estimated_bytes(), 6_651_904);
    }

    #[test]
    fn appends_kv_and_commits_tokens_in_layer_order() {
        let cfg = config();
        let mut state = Qwen35SequenceState::new(&cfg, 2).unwrap();
        let key = vec![1.0; 4 * 256];
        let value = vec![2.0; 4 * 256];
        assert!(state.commit_token().unwrap_err().contains("cannot commit"));
        state.append_attention_kv(3, &key, &value, &cfg).unwrap();
        state.commit_token().unwrap();
        assert_eq!(state.position, 1);
        assert_eq!(state.attention_layers[0].cache_len, 1);
        assert_eq!(state.attention_layers[0].key_cache[0], 1.0);
        assert_eq!(state.attention_layers[0].value_cache[0], 2.0);
    }

    #[test]
    fn rejects_wrong_kv_shapes_and_cache_overflow() {
        let cfg = config();
        let mut state = Qwen35SequenceState::new(&cfg, 1).unwrap();
        let key = vec![0.0; 4 * 256];
        let value = vec![0.0; 4 * 256];
        assert!(state.append_attention_kv(3, &key[..10], &value, &cfg).unwrap_err().contains("shape mismatch"));
        state.append_attention_kv(3, &key, &value, &cfg).unwrap();
        state.commit_token().unwrap();
        assert!(state.append_attention_kv(3, &key, &value, &cfg).unwrap_err().contains("full"));
    }

    #[test]
    fn rejects_layer_kind_mismatch_and_context_overflow() {
        let cfg = config();
        let mut state = Qwen35SequenceState::new(&cfg, 4).unwrap();
        assert!(state.recurrent_layer_mut(3).unwrap_err().contains("not recurrent"));
        assert!(state.attention_layer_mut(0).unwrap_err().contains("not full attention"));
        assert!(Qwen35SequenceState::new(&cfg, cfg.context_length + 1).unwrap_err().contains("exceeds model context"));
    }

    #[test]
    fn reset_clears_all_recurrent_and_attention_state() {
        let cfg = config();
        let mut state = Qwen35SequenceState::new(&cfg, 1).unwrap();
        state.recurrent_layer_mut(0).unwrap().matrix_state[0] = 7.0;
        state.recurrent_layer_mut(0).unwrap().conv_history[0] = 8.0;
        let key = vec![1.0; 4 * 256];
        let value = vec![2.0; 4 * 256];
        state.append_attention_kv(3, &key, &value, &cfg).unwrap();
        state.commit_token().unwrap();
        state.reset();
        assert_eq!(state.position, 0);
        assert_eq!(state.recurrent_layers[0].matrix_state[0], 0.0);
        assert_eq!(state.recurrent_layers[0].conv_history[0], 0.0);
        assert_eq!(state.attention_layers[0].key_cache[0], 0.0);
        assert_eq!(state.attention_layers[0].value_cache[0], 0.0);
        assert_eq!(state.attention_layers[0].cache_len, 0);
    }
}
