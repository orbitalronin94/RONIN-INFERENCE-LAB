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
    /// GGML token attributes: UNKNOWN=2, CONTROL=3, USER_DEFINED=4, etc.
    pub token_types: Vec<u32>,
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
        let token_types = required_u32_array(gguf, "tokenizer.ggml.token_type")?;
        let eos_token_id = required_u32(gguf, "tokenizer.ggml.eos_token_id")?;
        let bos_token_id = optional_u32(gguf, "tokenizer.ggml.bos_token_id")?;
        let padding_token_id = optional_u32(gguf, "tokenizer.ggml.padding_token_id")?;
        let add_bos_token = required_bool(gguf, "tokenizer.ggml.add_bos_token")?;
        let add_eos_token = required_bool(gguf, "tokenizer.ggml.add_eos_token")?;
        let chat_template = required_string(gguf, "tokenizer.chat_template")?;

        if tokens.is_empty() {
            return Err("tokenizer.ggml.tokens must not be empty".into());
        }
        if token_types.len() != tokens.len() {
            return Err(format!("tokenizer.ggml.token_type length {} does not match vocabulary length {}", token_types.len(), tokens.len()));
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
            token_types,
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

fn required_u32_array(gguf: &GgufFile, key: &str) -> Result<Vec<u32>, String> {
    match metadata_value(gguf, key)? {
        Value::Array(values) => values.iter().map(|value| match value {
            Scalar::Unsigned(value) => u32::try_from(*value)
                .map_err(|_| format!("GGUF metadata {key} contains a value exceeding u32")),
            Scalar::Signed(value) if *value >= 0 => u32::try_from(*value)
                .map_err(|_| format!("GGUF metadata {key} contains a value exceeding u32")),
            _ => Err(format!("GGUF metadata {key} must contain only non-negative integers")),
        }).collect(),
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
                ("tokenizer.ggml.token_type".into(), Value::Array(vec![Scalar::Unsigned(1), Scalar::Unsigned(1), Scalar::Unsigned(1)])),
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
        assert_eq!(metadata.token_types, vec![1, 1, 1]);
        assert_eq!(metadata.chat_template, "{{ messages }}");
    }

    #[test]
    fn rejects_missing_chat_template() {
        let mut gguf = fixture();
        gguf.metadata.retain(|(key, _)| key != "tokenizer.chat_template");
        assert!(TokenizerMetadata::from_gguf(&gguf).unwrap_err().contains("tokenizer.chat_template"));
    }

    #[test]
    fn rejects_token_type_length_mismatch() {
        let mut gguf = fixture();
        gguf.metadata.retain(|(key, _)| key != "tokenizer.ggml.token_type");
        gguf.metadata.push(("tokenizer.ggml.token_type".into(), Value::Array(vec![Scalar::Unsigned(1)])));
        assert!(TokenizerMetadata::from_gguf(&gguf).unwrap_err().contains("length"));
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


use std::collections::HashMap;

/// Executable byte-level BPE tokenizer for the Qwen3.5 GPT-2/Qwen35 contract.
/// Pretokenization is pinned to the selected llama.cpp revision.
pub struct Qwen35Tokenizer {
    metadata: TokenizerMetadata,
    token_to_id: HashMap<String, u32>,
    merge_ranks: HashMap<(String, String), usize>,
    pretokenizer: fancy_regex::Regex,
    special_tokens: Vec<(String, u32)>,
}

impl Qwen35Tokenizer {
    pub fn from_metadata(metadata: TokenizerMetadata) -> Result<Self, String> {
        if metadata.model != "gpt2" || metadata.pre != "qwen35" {
            return Err(format!("unsupported tokenizer contract: model={} pre={}", metadata.model, metadata.pre));
        }
        let token_to_id: HashMap<String, u32> = metadata.tokens.iter()
            .enumerate().map(|(id, token)| (token.clone(), id as u32)).collect();
        if token_to_id.len() != metadata.tokens.len() {
            return Err("tokenizer vocabulary contains duplicate token strings".into());
        }
        let mut merge_ranks = HashMap::with_capacity(metadata.merges.len());
        for (rank, merge) in metadata.merges.iter().enumerate() {
            let (left, right) = merge.split_once(' ')
                .ok_or_else(|| format!("invalid BPE merge at rank {rank}: missing separator"))?;
            if left.is_empty() || right.is_empty() {
                return Err(format!("invalid BPE merge at rank {rank}: empty side"));
            }
            if merge_ranks.insert((left.to_owned(), right.to_owned()), rank).is_some() {
                return Err(format!("duplicate BPE merge at rank {rank}"));
            }
        }
        let pattern = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let pretokenizer = fancy_regex::Regex::new(pattern)
            .map_err(|error| format!("invalid Qwen35 pre-tokenizer expression: {error}"))?;
        // Match llama.cpp: only UNKNOWN, CONTROL and USER_DEFINED attributes
        // are split as special tokens. Text shape alone is not authoritative.
        let mut special_tokens: Vec<(String, u32)> = metadata.tokens.iter().enumerate()
            .filter(|(id, _)| matches!(metadata.token_types[*id], 2..=4))
            .map(|(id, token)| (token.clone(), id as u32)).collect();
        special_tokens.sort_by_key(|token| std::cmp::Reverse(token.0.len()));
        Ok(Self { metadata, token_to_id, merge_ranks, pretokenizer, special_tokens })
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        Self::from_metadata(TokenizerMetadata::from_gguf(gguf)?)
    }

    pub fn vocab_size(&self) -> usize { self.metadata.vocab_size() }
    pub fn eos_token_id(&self) -> u32 { self.metadata.eos_token_id }

    /// Decode byte-level BPE ids. Special-token pieces are preserved unless
    /// skip_special_tokens is true, matching the usual tokenizer API contract.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        let mut bytes = Vec::new();
        let mut output = String::new();
        for &id in ids {
            let index = usize::try_from(id).map_err(|_| format!("token id {id} cannot fit usize"))?;
            let token = self.metadata.tokens.get(index)
                .ok_or_else(|| format!("token id {id} is outside vocabulary size {}", self.vocab_size()))?;
            match self.metadata.token_types[index] {
                2..=4 => {
                    if !skip_special_tokens {
                        flush_utf8(&mut bytes, &mut output)?;
                        output.push_str(token);
                    }
                }
                6 => {
                    let byte = parse_byte_token(token)
                        .ok_or_else(|| format!("BYTE token {id} has invalid spelling: {token:?}"))?;
                    bytes.push(byte);
                }
                1 => {
                    for character in token.chars() {
                        let byte = unicode_to_byte(character)
                            .ok_or_else(|| format!("token {id} contains a character outside the GPT-2 byte alphabet: {character:?}"))?;
                        bytes.push(byte);
                    }
                }
                token_type => return Err(format!("cannot decode unsupported GGML token type {token_type} at id {id}")),
            }
        }
        flush_utf8(&mut bytes, &mut output)?;
        Ok(output)
    }

    /// Encode with llama.cpp-compatible special-token partition semantics.
    /// USER_DEFINED tokens are always split; CONTROL/UNKNOWN tokens are split
    /// only when parse_special is true.
    pub fn encode_with_options(&self, text: &str, add_special_tokens: bool, parse_special: bool) -> Result<Vec<u32>, String> {
        let mut output = Vec::new();
        let mut cursor = 0;
        while cursor < text.len() {
            let next_special = self.find_next_special(text, cursor, parse_special);
            let (plain_end, special) = match next_special {
                Some((start, end, id)) => (start, Some((end, id))),
                None => (text.len(), None),
            };
            if plain_end > cursor { self.encode_plain(&text[cursor..plain_end], &mut output)?; }
            if let Some((end, id)) = special {
                output.push(id);
                cursor = end;
            } else {
                cursor = text.len();
            }
        }
        if add_special_tokens && self.metadata.add_bos_token {
            if let Some(bos) = self.metadata.bos_token_id { output.insert(0, bos); }
        }
        if add_special_tokens && self.metadata.add_eos_token { output.push(self.metadata.eos_token_id); }
        Ok(output)
    }

    /// Convenience for prompt rendering: parse embedded special-token strings.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, String> {
        self.encode_with_options(text, add_special_tokens, true)
    }

    fn find_next_special(&self, text: &str, from: usize, parse_special: bool) -> Option<(usize, usize, u32)> {
        let tail = &text[from..];
        self.special_tokens.iter()
            .filter(|(_, id)| {
                let token_type = self.metadata.token_types[*id as usize];
                parse_special || token_type == 4
            })
            .filter_map(|(token, id)| tail.find(token).map(|offset| (from + offset, from + offset + token.len(), *id)))
            .min_by_key(|(start, end, _)| (*start, usize::MAX - (end - start)))
    }

    fn encode_plain(&self, text: &str, output: &mut Vec<u32>) -> Result<(), String> {
        let mut covered_until = 0;
        for matched in self.pretokenizer.find_iter(text) {
            let matched = matched.map_err(|error| format!("Qwen35 pre-tokenization failed: {error}"))?;
            if matched.start() != covered_until {
                return Err(format!(
                    "Qwen35 pre-tokenizer left an uncovered byte range: {}..{}",
                    covered_until, matched.start()
                ));
            }
            if matched.end() <= matched.start() {
                return Err("Qwen35 pre-tokenizer produced an empty or reversed span".into());
            }
            self.encode_piece(&text[matched.start()..matched.end()], output)?;
            covered_until = matched.end();
        }
        if covered_until != text.len() {
            return Err(format!(
                "Qwen35 pre-tokenizer did not consume the full input: stopped at {covered_until} of {} bytes",
                text.len()
            ));
        }
        Ok(())
    }

    fn encode_piece(&self, piece: &str, output: &mut Vec<u32>) -> Result<(), String> {
        let mut symbols: Vec<String> = piece.as_bytes().iter()
            .map(|byte| byte_to_unicode(*byte).to_string()).collect();
        while symbols.len() > 1 {
            let best = symbols.windows(2).enumerate()
                .filter_map(|(index, pair)| self.merge_ranks.get(&(pair[0].clone(), pair[1].clone()))
                    .map(|rank| (index, *rank)))
                .min_by_key(|(index, rank)| (*rank, *index));
            let Some((index, _)) = best else { break };
            symbols[index] = format!("{}{}", symbols[index], symbols[index + 1]);
            symbols.remove(index + 1);
        }
        for symbol in symbols {
            let id = self.token_to_id.get(&symbol).copied()
                .ok_or_else(|| format!("BPE result is absent from GGUF vocabulary: {symbol:?}"))?;
            output.push(id);
        }
        Ok(())
    }
}

fn parse_byte_token(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 { return None; }
    u8::from_str_radix(hex, 16).ok()
}

fn flush_utf8(bytes: &mut Vec<u8>, output: &mut String) -> Result<(), String> {
    if !bytes.is_empty() {
        let decoded = String::from_utf8(std::mem::take(bytes))
            .map_err(|error| format!("decoded token sequence is not valid UTF-8: {error}"))?;
        output.push_str(&decoded);
    }
    Ok(())
}

fn unicode_to_byte(character: char) -> Option<u8> {
    (0u16..=255).find_map(|candidate| {
        let byte = candidate as u8;
        (byte_to_unicode(byte) == character).then_some(byte)
    })
}

/// GPT-2's reversible bytes-to-Unicode alphabet.
fn byte_to_unicode(byte: u8) -> char {
    let direct = |b: u8| (b'!'..=b'~').contains(&b)
        || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    if direct(byte) { return char::from_u32(byte as u32).unwrap(); }
    let skipped = (0u16..byte as u16).filter(|candidate| !direct(*candidate as u8)).count() as u32;
    char::from_u32(256 + skipped).unwrap()
}


#[cfg(test)]
mod executable_tests {
    use super::*;

    fn tiny_tokenizer() -> Qwen35Tokenizer {
        let mut tokens: Vec<String> = (0u16..=255).map(|byte| byte_to_unicode(byte as u8).to_string()).collect();
        tokens.push("ab".into());
        tokens.push("<|im_end|>".into());
        let metadata = TokenizerMetadata {
            model: "gpt2".into(),
            pre: "qwen35".into(),
            tokens,
            merges: vec!["a b".into()],
            token_types: { let mut types = vec![1; 256]; types.push(1); types.push(3); types },
            bos_token_id: None,
            eos_token_id: 257,
            padding_token_id: None,
            add_bos_token: false,
            add_eos_token: false,
            chat_template: "unused-test-template".into(),
        };
        Qwen35Tokenizer::from_metadata(metadata).unwrap()
    }

    #[test]
    fn gpt2_byte_alphabet_is_a_bijection() {
        let mapped: std::collections::HashSet<char> = (0u16..=255)
            .map(|byte| byte_to_unicode(byte as u8)).collect();
        assert_eq!(mapped.len(), 256);
        assert_eq!(byte_to_unicode(0), 'Ā');
        assert_eq!(byte_to_unicode(10), 'Ċ');
        assert_eq!(byte_to_unicode(32), 'Ġ');
        assert_eq!(byte_to_unicode(33), '!');
        assert_eq!(byte_to_unicode(255), 'ÿ');
    }

    #[test]
    fn applies_ranked_bpe_merge_and_encodes_utf8_bytes() {
        let tokenizer = tiny_tokenizer();
        assert_eq!(tokenizer.encode("ab", false).unwrap(), vec![256]);
        assert_eq!(tokenizer.encode("a", false).unwrap(), vec![b'a' as u32]);
        assert_eq!(tokenizer.encode("é", false).unwrap(), vec![195, 169]);
    }

    #[test]
    fn decodes_merged_utf8_and_special_tokens() {
        let tokenizer = tiny_tokenizer();
        assert_eq!(tokenizer.decode(&[256], false).unwrap(), "ab");
        assert_eq!(tokenizer.decode(&[195, 169], false).unwrap(), "é");
        assert_eq!(tokenizer.decode(&[257], false).unwrap(), "<|im_end|>");
        assert_eq!(tokenizer.decode(&[257], true).unwrap(), "");
    }

    #[test]
    fn encode_decode_round_trips_mixed_language_text_and_whitespace() {
        let tokenizer = tiny_tokenizer();
        let sample = "Hello, mundo! ¿Qué tal? 123\nTabs\tand spaces  \n漢字";
        let ids = tokenizer.encode(sample, false).unwrap();
        assert_eq!(tokenizer.decode(&ids, false).unwrap(), sample);
    }

    #[test]
    fn follows_llama_special_partition_modes() {
        let mut metadata = tiny_tokenizer().metadata;
        metadata.tokens.push("<|control|>".into());
        metadata.token_types.push(3);
        metadata.tokens.push("<|user|>".into());
        metadata.token_types.push(4);
        let tokenizer = Qwen35Tokenizer::from_metadata(metadata).unwrap();
        let plain = tokenizer.encode_with_options("<|control|><|user|>", false, false).unwrap();
        assert_eq!(plain.last(), Some(&259));
        assert!(!plain.contains(&258));
        let parsed = tokenizer.encode_with_options("<|control|><|user|>", false, true).unwrap();
        assert_eq!(parsed, vec![258, 259]);
    }

    #[test]
    fn decodes_raw_byte_tokens() {
        let mut metadata = tiny_tokenizer().metadata;
        metadata.tokens.push("<0xC3>".into());
        metadata.token_types.push(6);
        metadata.tokens.push("<0xA9>".into());
        metadata.token_types.push(6);
        let tokenizer = Qwen35Tokenizer::from_metadata(metadata).unwrap();
        assert_eq!(tokenizer.decode(&[258, 259], false).unwrap(), "é");
    }

    #[test]
    fn rejects_decode_ids_outside_vocabulary() {
        let tokenizer = tiny_tokenizer();
        assert!(tokenizer.decode(&[999], false).unwrap_err().contains("outside vocabulary"));
    }

    #[test]
    fn recognizes_added_special_tokens_without_splitting_them() {
        let tokenizer = tiny_tokenizer();
        assert_eq!(tokenizer.encode("<|im_end|>", false).unwrap(), vec![257]);
    }

    #[test]
    fn does_not_treat_normal_control_looking_text_as_special() {
        let mut metadata = tiny_tokenizer().metadata;
        metadata.tokens.push("<|ordinary|>".into());
        metadata.token_types.push(1);
        metadata.tokens.push("<|unknown|>".into());
        metadata.token_types.push(2);
        // Both literal strings are encoded as byte-level text except the
        // UNKNOWN-typed entry, which follows llama.cpp special-token caching.
        let tokenizer = Qwen35Tokenizer::from_metadata(metadata).unwrap();
        assert!(!tokenizer.special_tokens.iter().any(|(token, _)| token == "<|ordinary|>"));
        assert!(tokenizer.special_tokens.iter().any(|(token, _)| token == "<|unknown|>"));
    }

    #[test]
    fn pretokenizer_consumes_every_byte_in_mixed_input() {
        let tokenizer = tiny_tokenizer();
        let samples = [
            "plain ASCII",
            "¿Qué tal? 123",
            "line one\\nline two\\t",
            "漢字かなカナ",
            "emoji 🦊 and punctuation?!",
            "   trailing spaces   ",
        ];
        for sample in samples {
            let ids = tokenizer.encode(sample, false).unwrap();
            assert_eq!(tokenizer.decode(&ids, false).unwrap(), sample, "{sample:?}");
        }
    }

    #[test]
    fn refuses_wrong_pre_tokenizer_contract() {
        let mut metadata = tiny_tokenizer().metadata;
        metadata.pre = "gpt2".into();
        assert!(matches!(Qwen35Tokenizer::from_metadata(metadata), Err(error) if error.contains("unsupported tokenizer contract")));
    }
}
