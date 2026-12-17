//! Metadata-derived Qwen3.5 model contract.
//!
//! This validates the hybrid architecture before tensor binding or graph
//! construction. It never silently treats Qwen3.5 as a conventional Transformer.

use crate::gguf::{GgufFile, Scalar, Value};

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35Config {
    pub block_count: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub attention_head_count: usize,
    pub attention_head_count_kv: usize,
    pub attention_key_length: usize,
    pub attention_value_length: usize,
    pub context_length: usize,
    pub rope_freq_base: f32,
    pub rms_norm_epsilon: f32,
    pub rope_dimension_count: usize,
    pub rope_dimension_sections: Vec<usize>,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_conv_kernel: usize,
    /// true = recurrent Gated DeltaNet; false = full attention.
    pub recurrent_layers: Vec<bool>,
    pub vocab_size: usize,
}

impl Qwen35Config {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let architecture = string(gguf, "general.architecture")?;
        if architecture != "qwen35" {
            return Err(format!("unsupported model architecture: {architecture}"));
        }
        let block_count = positive_usize(gguf, "qwen35.block_count")?;
        let embedding_length = positive_usize(gguf, "qwen35.embedding_length")?;
        let feed_forward_length = positive_usize(gguf, "qwen35.feed_forward_length")?;
        let attention_head_count = positive_usize(gguf, "qwen35.attention.head_count")?;
        let attention_head_count_kv = positive_usize(gguf, "qwen35.attention.head_count_kv")?;
        let attention_key_length = positive_usize(gguf, "qwen35.attention.key_length")?;
        let attention_value_length = positive_usize(gguf, "qwen35.attention.value_length")?;
        let context_length = positive_usize(gguf, "qwen35.context_length")?;
        let rope_freq_base = positive_f32(gguf, "qwen35.rope.freq_base")?;
        let rms_norm_epsilon = positive_f32(gguf, "qwen35.attention.layer_norm_rms_epsilon")?;
        let rope_dimension_count = positive_usize(gguf, "qwen35.rope.dimension_count")?;
        let rope_dimension_sections = usize_array(gguf, "qwen35.rope.dimension_sections")?;
        let ssm_inner_size = positive_usize(gguf, "qwen35.ssm.inner_size")?;
        let ssm_state_size = positive_usize(gguf, "qwen35.ssm.state_size")?;
        let ssm_group_count = positive_usize(gguf, "qwen35.ssm.group_count")?;
        let ssm_time_step_rank = positive_usize(gguf, "qwen35.ssm.time_step_rank")?;
        let ssm_conv_kernel = positive_usize(gguf, "qwen35.ssm.conv_kernel")?;
        let vocab_size = match get(gguf, "tokenizer.ggml.tokens")? {
            Value::Array(tokens) => tokens.len(),
            _ => return Err("tokenizer.ggml.tokens must be an array".into()),
        };
        let recurrent_layers = match find(gguf, "qwen35.attention.recurrent_layers") {
            Some(Value::Array(values)) => values.iter().map(|value| match value {
                Scalar::Bool(value) => Ok::<bool, String>(*value),
                _ => Err("qwen35.attention.recurrent_layers must contain booleans".into()),
            }).collect::<Result<Vec<_>, _>>()?,
            Some(_) => return Err("qwen35.attention.recurrent_layers must be an array".into()),
            None => (0..block_count).map(|index| index % 4 != 3).collect(),
        };

        if recurrent_layers.len() != block_count {
            return Err(format!(
                "recurrent layer mask length {} does not match block_count {block_count}",
                recurrent_layers.len()
            ));
        }
        if !attention_head_count.is_multiple_of(attention_head_count_kv) {
            return Err("attention_head_count must be divisible by attention_head_count_kv".into());
        }
        if rope_dimension_count > embedding_length {
            return Err("rope dimension count exceeds embedding length".into());
        }
        let sections_total = rope_dimension_sections.iter().try_fold(0usize, |sum, value| {
            sum.checked_add(*value).ok_or_else(|| "RoPE section sum overflow".to_string())
        })?;
        if sections_total.checked_mul(2) != Some(rope_dimension_count) {
            return Err(format!(
                "twice the RoPE section sum {} does not match rope dimension count {rope_dimension_count}", sections_total.saturating_mul(2)
            ));
        }
        if !ssm_inner_size.is_multiple_of(ssm_group_count) {
            return Err("SSM inner size must be divisible by SSM group count".into());
        }
        if vocab_size == 0 {
            return Err("tokenizer vocabulary must not be empty".into());
        }

        Ok(Self {
            block_count, embedding_length, feed_forward_length,
            attention_head_count, attention_head_count_kv,
            attention_key_length, attention_value_length, context_length,
            rope_freq_base, rms_norm_epsilon,
            rope_dimension_count, rope_dimension_sections,
            ssm_inner_size, ssm_state_size, ssm_group_count,
            ssm_time_step_rank, ssm_conv_kernel, recurrent_layers, vocab_size,
        })
    }

    pub fn full_attention_layer_indices(&self) -> Vec<usize> {
        self.recurrent_layers.iter().enumerate()
            .filter_map(|(index, recurrent)| (!recurrent).then_some(index))
            .collect()
    }
}

fn find<'a>(gguf: &'a GgufFile, key: &str) -> Option<&'a Value> {
    gguf.metadata.iter().find(|(candidate, _)| candidate == key).map(|(_, value)| value)
}

fn get<'a>(gguf: &'a GgufFile, key: &str) -> Result<&'a Value, String> {
    find(gguf, key).ok_or_else(|| format!("missing required GGUF metadata key: {key}"))
}

fn string(gguf: &GgufFile, key: &str) -> Result<String, String> {
    match get(gguf, key)? {
        Value::String(value) => Ok(value.clone()),
        _ => Err(format!("GGUF metadata {key} must be a string")),
    }
}

fn positive_f32(gguf: &GgufFile, key: &str) -> Result<f32, String> {
    let value = match get(gguf, key)? {
        Value::Float(value) => *value as f32,
        _ => return Err(format!("GGUF metadata {key} must be a floating-point value")),
    };
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("GGUF metadata {key} must be finite and positive"));
    }
    Ok(value)
}

fn positive_usize(gguf: &GgufFile, key: &str) -> Result<usize, String> {
    let raw = match get(gguf, key)? {
        Value::Unsigned(value) => *value,
        Value::Signed(value) if *value > 0 => *value as u64,
        _ => return Err(format!("GGUF metadata {key} must be a positive integer")),
    };
    let value = usize::try_from(raw).map_err(|_| format!("GGUF metadata {key} exceeds usize"))?;
    if value == 0 { return Err(format!("GGUF metadata {key} must be positive")); }
    Ok(value)
}

fn usize_array(gguf: &GgufFile, key: &str) -> Result<Vec<usize>, String> {
    match get(gguf, key)? {
        Value::Array(values) => values.iter().map(|value| {
            let raw = match value {
                Scalar::Unsigned(value) => *value,
                Scalar::Signed(value) if *value >= 0 => *value as u64,
                _ => return Err(format!("GGUF metadata {key} must contain non-negative integers")),
            };
            usize::try_from(raw).map_err(|_| format!("GGUF metadata {key} contains a value exceeding usize"))
        }).collect(),
        _ => Err(format!("GGUF metadata {key} must be an array")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> GgufFile {
        GgufFile {
            version: 3, alignment: 32, data_offset: 0, file_size: 0, tensors: Vec::new(),
            metadata: vec![
                ("general.architecture".into(), Value::String("qwen35".into())),
                ("qwen35.block_count".into(), Value::Unsigned(4)),
                ("qwen35.embedding_length".into(), Value::Unsigned(2560)),
                ("qwen35.feed_forward_length".into(), Value::Unsigned(9216)),
                ("qwen35.attention.head_count".into(), Value::Unsigned(16)),
                ("qwen35.attention.head_count_kv".into(), Value::Unsigned(4)),
                ("qwen35.attention.key_length".into(), Value::Unsigned(256)),
                ("qwen35.attention.value_length".into(), Value::Unsigned(256)),
                ("qwen35.context_length".into(), Value::Unsigned(262144)),
                ("qwen35.rope.freq_base".into(), Value::Float(10_000_000.0)),
                ("qwen35.attention.layer_norm_rms_epsilon".into(), Value::Float(1.0e-6)),
                ("qwen35.rope.dimension_count".into(), Value::Unsigned(64)),
                ("qwen35.rope.dimension_sections".into(), Value::Array(vec![
                    Scalar::Unsigned(11), Scalar::Unsigned(11), Scalar::Unsigned(10), Scalar::Unsigned(0),
                ])),
                ("qwen35.ssm.inner_size".into(), Value::Unsigned(4096)),
                ("qwen35.ssm.state_size".into(), Value::Unsigned(128)),
                ("qwen35.ssm.group_count".into(), Value::Unsigned(16)),
                ("qwen35.ssm.time_step_rank".into(), Value::Unsigned(32)),
                ("qwen35.ssm.conv_kernel".into(), Value::Unsigned(4)),
                ("qwen35.attention.recurrent_layers".into(), Value::Array(vec![
                    Scalar::Bool(true), Scalar::Bool(true), Scalar::Bool(true), Scalar::Bool(false),
                ])),
                ("tokenizer.ggml.tokens".into(), Value::Array(vec![Scalar::String("a".into())])),
            ],
        }
    }

    #[test]
    fn extracts_hybrid_layer_schedule_and_dimensions() {
        let config = Qwen35Config::from_gguf(&fixture()).unwrap();
        assert_eq!(config.block_count, 4);
        assert_eq!(config.embedding_length, 2560);
        assert_eq!(config.ssm_inner_size, 4096);
        assert_eq!(config.full_attention_layer_indices(), vec![3]);
    }

    #[test]
    fn uses_three_to_one_fallback_only_when_mask_is_absent() {
        let mut gguf = fixture();
        gguf.metadata.retain(|(key, _)| key != "qwen35.attention.recurrent_layers");
        let config = Qwen35Config::from_gguf(&gguf).unwrap();
        assert_eq!(config.recurrent_layers, vec![true, true, true, false]);
    }

    #[test]
    fn rejects_bad_rope_section_sum() {
        let mut gguf = fixture();
        for (key, value) in &mut gguf.metadata {
            if key == "qwen35.rope.dimension_sections" {
                *value = Value::Array(vec![Scalar::Unsigned(8)]);
            }
        }
        assert!(Qwen35Config::from_gguf(&gguf).unwrap_err().contains("RoPE section sum"));
    }

    #[test]
    fn rejects_recurrent_mask_shape_mismatch() {
        let mut gguf = fixture();
        for (key, value) in &mut gguf.metadata {
            if key == "qwen35.attention.recurrent_layers" {
                *value = Value::Array(vec![Scalar::Bool(true)]);
            }
        }
        assert!(Qwen35Config::from_gguf(&gguf).unwrap_err().contains("mask length"));
    }
}
