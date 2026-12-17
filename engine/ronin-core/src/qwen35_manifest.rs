//! Exact tensor-name, shape and quantization manifest for the pinned Qwen3.5 GGUF.
//!
//! The manifest is metadata validation only. It does not bind or execute tensors.

use crate::gguf::{GgufFile, TensorInfo};
use crate::qwen35_config::Qwen35Config;
use std::collections::BTreeMap;

const F32: u32 = 0;
const Q8_0: u32 = 8;
const Q4_K: u32 = 12;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35Manifest {
    pub tensor_count: usize,
    pub recurrent_layer_count: usize,
    pub full_attention_layer_count: usize,
}

impl Qwen35Manifest {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let config = Qwen35Config::from_gguf(gguf)?;
        let key_length = positive_usize(gguf, "qwen35.attention.key_length")?;
        let value_length = positive_usize(gguf, "qwen35.attention.value_length")?;
        Self::validate(gguf, &config, key_length, value_length)
    }

    pub fn validate(
        gguf: &GgufFile,
        config: &Qwen35Config,
        key_length: usize,
        value_length: usize,
    ) -> Result<Self, String> {
        if key_length == 0 || value_length == 0 {
            return Err("Qwen3.5 attention key/value lengths must be positive".into());
        }
        let hidden = config.embedding_length;
        let ffn = config.feed_forward_length;
        let q_width = config.attention_head_count
            .checked_mul(key_length)
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| "Q projection width overflow".to_string())?;
        let kv_key_width = config.attention_head_count_kv
            .checked_mul(key_length)
            .ok_or_else(|| "KV key width overflow".to_string())?;
        let kv_value_width = config.attention_head_count_kv
            .checked_mul(value_length)
            .ok_or_else(|| "KV value width overflow".to_string())?;
        let attention_output_width = config.attention_head_count
            .checked_mul(value_length)
            .ok_or_else(|| "attention output width overflow".to_string())?;
        let recurrent_head_count = config.ssm_inner_size / config.ssm_state_size;
        if !config.ssm_inner_size.is_multiple_of(config.ssm_state_size) {
            return Err("SSM inner size must be divisible by state size".into());
        }
        let recurrent_key_width = config.ssm_group_count
            .checked_mul(config.ssm_state_size)
            .ok_or_else(|| "recurrent key width overflow".to_string())?;
        let recurrent_qkv_width = recurrent_key_width
            .checked_mul(2)
            .and_then(|value| value.checked_add(config.ssm_inner_size))
            .ok_or_else(|| "recurrent QKV width overflow".to_string())?;

        let mut expected = BTreeMap::<String, (Vec<u64>, u32)>::new();
        add(&mut expected, "output_norm.weight", vec![hidden], F32)?;
        add(&mut expected, "token_embd.weight", vec![hidden, config.vocab_size], Q4_K)?;

        let mut recurrent_layer_count = 0usize;
        let mut full_attention_layer_count = 0usize;
        for (layer, recurrent) in config.recurrent_layers.iter().copied().enumerate() {
            let prefix = format!("blk.{layer}.");
            add(&mut expected, &format!("{prefix}attn_norm.weight"), vec![hidden], F32)?;
            add(&mut expected, &format!("{prefix}post_attention_norm.weight"), vec![hidden], F32)?;
            add(&mut expected, &format!("{prefix}ffn_gate.weight"), vec![hidden, ffn], Q4_K)?;
            add(&mut expected, &format!("{prefix}ffn_up.weight"), vec![hidden, ffn], Q4_K)?;
            add(&mut expected, &format!("{prefix}ffn_down.weight"), vec![ffn, hidden], Q4_K)?;

            if recurrent {
                recurrent_layer_count += 1;
                add(&mut expected, &format!("{prefix}attn_qkv.weight"), vec![hidden, recurrent_qkv_width], Q8_0)?;
                add(&mut expected, &format!("{prefix}attn_gate.weight"), vec![hidden, config.ssm_inner_size], Q8_0)?;
                add(&mut expected, &format!("{prefix}ssm_alpha.weight"), vec![hidden, recurrent_head_count], Q8_0)?;
                add(&mut expected, &format!("{prefix}ssm_beta.weight"), vec![hidden, recurrent_head_count], Q8_0)?;
                add(&mut expected, &format!("{prefix}ssm_out.weight"), vec![config.ssm_inner_size, hidden], Q8_0)?;
                add(&mut expected, &format!("{prefix}ssm_a"), vec![recurrent_head_count], F32)?;
                add(&mut expected, &format!("{prefix}ssm_conv1d.weight"), vec![config.ssm_conv_kernel, recurrent_qkv_width], F32)?;
                add(&mut expected, &format!("{prefix}ssm_dt.bias"), vec![recurrent_head_count], F32)?;
                add(&mut expected, &format!("{prefix}ssm_norm.weight"), vec![config.ssm_state_size], F32)?;
            } else {
                full_attention_layer_count += 1;
                add(&mut expected, &format!("{prefix}attn_q.weight"), vec![hidden, q_width], Q8_0)?;
                add(&mut expected, &format!("{prefix}attn_k.weight"), vec![hidden, kv_key_width], Q8_0)?;
                add(&mut expected, &format!("{prefix}attn_v.weight"), vec![hidden, kv_value_width], Q8_0)?;
                add(&mut expected, &format!("{prefix}attn_output.weight"), vec![attention_output_width, hidden], Q8_0)?;
                add(&mut expected, &format!("{prefix}attn_q_norm.weight"), vec![key_length], F32)?;
                add(&mut expected, &format!("{prefix}attn_k_norm.weight"), vec![key_length], F32)?;
            }
        }

        let mut actual = BTreeMap::<String, &TensorInfo>::new();
        for tensor in &gguf.tensors {
            if actual.insert(tensor.name.clone(), tensor).is_some() {
                return Err(format!("duplicate tensor name in GGUF: {}", tensor.name));
            }
        }
        for (name, (dimensions, ggml_type)) in &expected {
            let tensor = actual.get(name)
                .ok_or_else(|| format!("missing Qwen3.5 tensor: {name}"))?;
            if tensor.dimensions != *dimensions {
                return Err(format!(
                    "tensor {name} dimensions mismatch: actual {:?}, expected {:?}",
                    tensor.dimensions, dimensions
                ));
            }
            if tensor.ggml_type != *ggml_type {
                return Err(format!(
                    "tensor {name} GGML type mismatch: actual {}, expected {}",
                    tensor.ggml_type, ggml_type
                ));
            }
        }
        for name in actual.keys() {
            if !expected.contains_key(name) {
                return Err(format!("unexpected Qwen3.5 tensor: {name}"));
            }
        }
        if actual.len() != expected.len() {
            return Err(format!(
                "Qwen3.5 tensor count mismatch: actual {}, expected {}",
                actual.len(), expected.len()
            ));
        }

        Ok(Self {
            tensor_count: actual.len(),
            recurrent_layer_count,
            full_attention_layer_count,
        })
    }
}

fn add(
    expected: &mut BTreeMap<String, (Vec<u64>, u32)>,
    name: &str,
    dimensions: Vec<usize>,
    ggml_type: u32,
) -> Result<(), String> {
    let dimensions = dimensions.into_iter().map(|value| {
        u64::try_from(value).map_err(|_| format!("tensor {name} dimension exceeds u64"))
    }).collect::<Result<Vec<_>, _>>()?;
    if expected.insert(name.to_owned(), (dimensions, ggml_type)).is_some() {
        return Err(format!("internal manifest generated duplicate tensor: {name}"));
    }
    Ok(())
}

fn positive_usize(gguf: &GgufFile, key: &str) -> Result<usize, String> {
    let value = gguf.metadata.iter().find(|(candidate, _)| candidate == key)
        .map(|(_, value)| value)
        .ok_or_else(|| format!("missing required GGUF metadata key: {key}"))?;
    let raw = match value {
        crate::gguf::Value::Unsigned(value) => *value,
        crate::gguf::Value::Signed(value) if *value > 0 => *value as u64,
        _ => return Err(format!("GGUF metadata {key} must be a positive integer")),
    };
    let value = usize::try_from(raw).map_err(|_| format!("GGUF metadata {key} exceeds usize"))?;
    if value == 0 { return Err(format!("GGUF metadata {key} must be positive")); }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{Scalar, Value};

    fn fixture() -> GgufFile {
        let mut metadata = vec![
            ("general.architecture".into(), Value::String("qwen35".into())),
            ("qwen35.block_count".into(), Value::Unsigned(4)),
            ("qwen35.embedding_length".into(), Value::Unsigned(2560)),
            ("qwen35.feed_forward_length".into(), Value::Unsigned(9216)),
            ("qwen35.attention.head_count".into(), Value::Unsigned(16)),
            ("qwen35.attention.head_count_kv".into(), Value::Unsigned(4)),
            ("qwen35.attention.key_length".into(), Value::Unsigned(256)),
            ("qwen35.attention.value_length".into(), Value::Unsigned(256)),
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
        ];
        let config = Qwen35Config::from_gguf(&GgufFile {
            version: 3, alignment: 32, data_offset: 0, file_size: 0,
            metadata: metadata.clone(), tensors: Vec::new(),
        }).unwrap();
        let hidden = config.embedding_length;
        let ffn = config.feed_forward_length;
        let mut tensors = vec![
            TensorInfo { name: "output_norm.weight".into(), dimensions: vec![hidden as u64], ggml_type: F32, offset: 0, bytes: 0 },
            TensorInfo { name: "token_embd.weight".into(), dimensions: vec![hidden as u64, 1], ggml_type: Q4_K, offset: 0, bytes: 0 },
        ];
        for layer in 0..4 {
            let p = format!("blk.{layer}.");
            for (name, dims, ty) in [
                ("attn_norm.weight", vec![hidden], F32),
                ("post_attention_norm.weight", vec![hidden], F32),
                ("ffn_gate.weight", vec![hidden, ffn], Q4_K),
                ("ffn_up.weight", vec![hidden, ffn], Q4_K),
                ("ffn_down.weight", vec![ffn, hidden], Q4_K),
            ] {
                tensors.push(TensorInfo { name: format!("{p}{name}"), dimensions: dims.into_iter().map(|v| v as u64).collect(), ggml_type: ty, offset: 0, bytes: 0 });
            }
            if layer == 3 {
                for (name, dims, ty) in [
                    ("attn_q.weight", vec![hidden, 8192], Q8_0),
                    ("attn_k.weight", vec![hidden, 1024], Q8_0),
                    ("attn_v.weight", vec![hidden, 1024], Q8_0),
                    ("attn_output.weight", vec![4096, hidden], Q8_0),
                    ("attn_q_norm.weight", vec![256], F32),
                    ("attn_k_norm.weight", vec![256], F32),
                ] {
                    tensors.push(TensorInfo { name: format!("{p}{name}"), dimensions: dims.into_iter().map(|v| v as u64).collect(), ggml_type: ty, offset: 0, bytes: 0 });
                }
            } else {
                for (name, dims, ty) in [
                    ("attn_qkv.weight", vec![hidden, 8192], Q8_0),
                    ("attn_gate.weight", vec![hidden, 4096], Q8_0),
                    ("ssm_alpha.weight", vec![hidden, 32], Q8_0),
                    ("ssm_beta.weight", vec![hidden, 32], Q8_0),
                    ("ssm_out.weight", vec![4096, hidden], Q8_0),
                    ("ssm_a", vec![32], F32),
                    ("ssm_conv1d.weight", vec![4, 8192], F32),
                    ("ssm_dt.bias", vec![32], F32),
                    ("ssm_norm.weight", vec![128], F32),
                ] {
                    tensors.push(TensorInfo { name: format!("{p}{name}"), dimensions: dims.into_iter().map(|v| v as u64).collect(), ggml_type: ty, offset: 0, bytes: 0 });
                }
            }
        }
        metadata.retain(|(key, _)| key != "tokenizer.ggml.tokens");
        metadata.push(("tokenizer.ggml.tokens".into(), Value::Array(vec![Scalar::String("a".into())])));
        GgufFile { version: 3, alignment: 32, data_offset: 0, file_size: 0, metadata, tensors }
    }

    #[test]
    fn validates_recurrent_and_full_attention_tensor_sets() {
        let gguf = fixture();
        let manifest = Qwen35Manifest::from_gguf(&gguf).unwrap();
        assert_eq!(manifest.tensor_count, 55);
        assert_eq!(manifest.recurrent_layer_count, 3);
        assert_eq!(manifest.full_attention_layer_count, 1);
    }

    #[test]
    fn rejects_missing_tensor() {
        let mut gguf = fixture();
        gguf.tensors.retain(|tensor| tensor.name != "blk.0.ssm_out.weight");
        assert!(Qwen35Manifest::from_gguf(&gguf).unwrap_err().contains("missing Qwen3.5 tensor"));
    }

    #[test]
    fn rejects_wrong_shape_and_quantization_type() {
        let mut gguf = fixture();
        let tensor = gguf.tensors.iter_mut().find(|tensor| tensor.name == "blk.3.attn_q.weight").unwrap();
        tensor.dimensions[1] = 4096;
        assert!(Qwen35Manifest::from_gguf(&gguf).unwrap_err().contains("dimensions mismatch"));

        let mut gguf = fixture();
        let tensor = gguf.tensors.iter_mut().find(|tensor| tensor.name == "blk.0.ffn_gate.weight").unwrap();
        tensor.ggml_type = Q8_0;
        assert!(Qwen35Manifest::from_gguf(&gguf).unwrap_err().contains("GGML type mismatch"));
    }

    #[test]
    fn rejects_unexpected_and_duplicate_tensors() {
        let mut gguf = fixture();
        gguf.tensors.push(TensorInfo { name: "blk.0.unknown.weight".into(), dimensions: vec![1], ggml_type: F32, offset: 0, bytes: 0 });
        assert!(Qwen35Manifest::from_gguf(&gguf).unwrap_err().contains("unexpected Qwen3.5 tensor"));

        let mut gguf = fixture();
        gguf.tensors.push(gguf.tensors[0].clone());
        assert!(Qwen35Manifest::from_gguf(&gguf).unwrap_err().contains("duplicate tensor name"));
    }
}
