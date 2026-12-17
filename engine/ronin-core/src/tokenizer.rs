//! Strict extraction of tokenizer and chat-template metadata from GGUF.
//!
//! This is metadata validation only: BPE pre-tokenization and token encoding
//! are implemented separately so model execution never silently substitutes a
//! generic tokenizer or chat template.

use crate::gguf::{GgufFile, Scalar, Value};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizerMetadata {
    pub model: String,
    pub pre: String,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: u32,
    pub padding_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub add_eos_token: bool,
    pub chat_template: String,
}

impl TokenizerMetadata {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let model = required_string(gguf, "tokenizer.ggml.model")?;
        let pre = required_string(gguf, "tokenizer.ggml.pre")?;
        let tokens = required_string_array(gguf, "tokenizer.ggml.tokens")?;
        let merges = required_string_array(gguf, "tokenizer.ggml.merges")?;
        let eos_token_id = required_u32(gguf, "tokenizer.ggml.eos_token_id")?;
        let bos_token_id = optional_u32(gguf, "tokenizer.ggml.bos_token_id")?;
        let padding_token_id = optional_u32(gguf, "tokenizer.ggml.padding_token_id")?;
        let add_bos_token = required_bool(gguf, "tokenizer.ggml.add_bos_token")?;
        let add_eos_token = required_bool(gguf, "tokenizer.ggml.add_eos_token")?;
        let chat_template = required_string(gguf, "tokenizer.chat_template")?;

        if tokens.is_empty() {
            return Err("tokenizer.ggml.tokens must not be empty".into());
        }
        if chat_template.trim().is_empty() {
            return Err("tokenizer.chat_template must not be empty".into());
        }
        for (key, id) in [
            ("tokenizer.ggml.bos_token_id", bos_token_id),
            ("tokenizer.ggml.eos_token_id", Some(eos_token_id)),
            ("tokenizer.ggml.padding_token_id", padding_token_id),
        ] {
            if let Some(id) = id {
                if id as usize >= tokens.len() {
                    return Err(format!("{key}={id} is outside vocabulary size {}", tokens.len()));
                }
            }
        }

        Ok(Self {
            model,
            pre,
            tokens,
            merges,
            bos_token_id,
            eos_token_id,
            padding_token_id,
            add_bos_token,
            add_eos_token,
            chat_template,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
}

fn metadata_value<'a>(gguf: &'a GgufFile, key: &str) -> Result<&'a Value, String> {
    gguf.metadata
        .iter()
        .find(|(candidate, _)| candidate == key)
        .map(|(_, value)| value)
        .ok_or_else(|| format!("missing required GGUF metadata key: {key}"))
}

fn required_string(gguf: &GgufFile, key: &str) -> Result<String, String> {
    match metadata_value(gguf, key)? {
        Value::String(value) => Ok(value.clone()),
        _ => Err(format!("GGUF metadata {key} must be a string")),
    }
}

fn required_string_array(gguf: &GgufFile, key: &str) -> Result<Vec<String>, String> {
    match metadata_value(gguf, key)? {
        Value::Array(values) => values
            .iter()
            .map(|value| match value {
                Scalar::String(value) => Ok(value.clone()),
                _ => Err(format!("GGUF metadata {key} must contain only strings")),
            })
            .collect(),
        _ => Err(format!("GGUF metadata {key} must be an array")),
    }
}

fn required_u32(gguf: &GgufFile, key: &str) -> Result<u32, String> {
    match metadata_value(gguf, key)? {
        Value::Unsigned(value) => u32::try_from(*value)
            .map_err(|_| format!("GGUF metadata {key} exceeds u32")),
        Value::Signed(value) if *value >= 0 => u32::try_from(*value)
            .map_err(|_| format!("GGUF metadata {key} exceeds u32")),
        _ => Err(format!("GGUF metadata {key} must be a non-negative integer")),
    }
}

fn optional_u32(gguf: &GgufFile, key: &str) -> Result<Option<u32>, String> {
    match gguf.metadata.iter().find(|(candidate, _)| candidate == key) {
        None => Ok(None),
        Some((_, Value::Unsigned(value))) => u32::try_from(*value)
            .map(Some).map_err(|_| format!("GGUF metadata {key} exceeds u32")),
        Some((_, Value::Signed(value))) if *value >= 0 => u32::try_from(*value)
            .map(Some).map_err(|_| format!("GGUF metadata {key} exceeds u32")),
        Some(_) => Err(format!("GGUF metadata {key} must be a non-negative integer")),
    }
}

fn required_bool(gguf: &GgufFile, key: &str) -> Result<bool, String> {
    match metadata_value(gguf, key)? {
        Value::Bool(value) => Ok(*value),
        _ => Err(format!("GGUF metadata {key} must be boolean")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> GgufFile {
        GgufFile {
            version: 3,
            alignment: 32,
            data_offset: 0,
            file_size: 0,
            tensors: Vec::new(),
            metadata: vec![
                ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Value::String("qwen35".into())),
                ("tokenizer.ggml.tokens".into(), Value::Array(vec![
                    Scalar::String("zero".into()),
                    Scalar::String("one".into()),
                    Scalar::String("two".into()),
                ])),
                ("tokenizer.ggml.merges".into(), Value::Array(vec![
                    Scalar::String("a b".into()),
                ])),
                ("tokenizer.ggml.bos_token_id".into(), Value::Unsigned(1)),
                ("tokenizer.ggml.eos_token_id".into(), Value::Unsigned(2)),
                ("tokenizer.ggml.padding_token_id".into(), Value::Unsigned(0)),
                ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
                ("tokenizer.ggml.add_eos_token".into(), Value::Bool(false)),
                ("tokenizer.chat_template".into(), Value::String("{{ messages }}".into())),
            ],
        }
    }

    #[test]
    fn extracts_exact_tokenizer_contract() {
        let metadata = TokenizerMetadata::from_gguf(&fixture()).unwrap();
        assert_eq!(metadata.model, "gpt2");
        assert_eq!(metadata.pre, "qwen35");
        assert_eq!(metadata.vocab_size(), 3);
        assert_eq!(metadata.eos_token_id, 2);
        assert_eq!(metadata.padding_token_id, Some(0));
        assert!(!metadata.add_bos_token);
        assert!(!metadata.add_eos_token);
        assert_eq!(metadata.merges, vec!["a b"]);
        assert_eq!(metadata.chat_template, "{{ messages }}");
    }

    #[test]
    fn rejects_missing_chat_template() {
        let mut gguf = fixture();
        gguf.metadata.retain(|(key, _)| key != "tokenizer.chat_template");
        assert!(TokenizerMetadata::from_gguf(&gguf).unwrap_err().contains("tokenizer.chat_template"));
    }

    #[test]
    fn rejects_special_token_outside_vocabulary() {
        let mut gguf = fixture();
        for (key, value) in &mut gguf.metadata {
            if key == "tokenizer.ggml.eos_token_id" {
                *value = Value::Unsigned(99);
            }
        }
        assert!(TokenizerMetadata::from_gguf(&gguf).unwrap_err().contains("outside vocabulary"));
    }

    #[test]
    fn rejects_non_string_token_entries() {
        let mut gguf = fixture();
        for (key, value) in &mut gguf.metadata {
            if key == "tokenizer.ggml.tokens" {
                *value = Value::Array(vec![Scalar::Unsigned(1)]);
            }
        }
        assert!(TokenizerMetadata::from_gguf(&gguf).unwrap_err().contains("only strings"));
    }
}
