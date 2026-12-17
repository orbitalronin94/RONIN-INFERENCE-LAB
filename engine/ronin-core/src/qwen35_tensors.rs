//! Zero-copy named tensor access for the validated Qwen3.5 GGUF.
//!
//! The store retains references to the parsed GGUF and mmap. Tensor payloads
//! are borrowed slices; this module never copies or casts quantized bytes.

use crate::gguf::{GgufFile, MappedFile, TensorInfo};
use crate::qwen35_config::Qwen35Config;
use crate::qwen35_manifest::Qwen35Manifest;
use std::collections::HashMap;

pub struct Qwen35TensorStore<'a> {
    gguf: &'a GgufFile,
    mapping: &'a MappedFile,
    config: Qwen35Config,
    manifest: Qwen35Manifest,
    by_name: HashMap<&'a str, &'a TensorInfo>,
}

pub struct Qwen35TensorView<'a> {
    info: &'a TensorInfo,
    bytes: &'a [u8],
}

impl<'a> Qwen35TensorStore<'a> {
    pub fn new(gguf: &'a GgufFile, mapping: &'a MappedFile) -> Result<Self, String> {
        let config = Qwen35Config::from_gguf(gguf)?;
        let manifest = Qwen35Manifest::from_gguf(gguf)?;
        let mut by_name = HashMap::with_capacity(gguf.tensors.len());
        for tensor in &gguf.tensors {
            if by_name.insert(tensor.name.as_str(), tensor).is_some() {
                return Err(format!("duplicate tensor name while building Qwen3.5 store: {}", tensor.name));
            }
        }
        // Validate the mapping/file relationship before exposing any views.
        if mapping.len() as u64 != gguf.file_size {
            return Err("mapped file size does not match parsed Qwen3.5 GGUF".into());
        }
        Ok(Self { gguf, mapping, config, manifest, by_name })
    }

    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    pub fn manifest(&self) -> &Qwen35Manifest {
        &self.manifest
    }

    pub fn tensor_count(&self) -> usize {
        self.by_name.len()
    }

    pub fn tensor(&self, name: &str) -> Result<Qwen35TensorView<'a>, String> {
        let info = self.by_name.get(name)
            .copied()
            .ok_or_else(|| format!("Qwen3.5 tensor not found: {name}"))?;
        let bytes = self.gguf.tensor_bytes(self.mapping, info)
            .map_err(|error| format!("cannot map Qwen3.5 tensor {name}: {error}"))?;
        Ok(Qwen35TensorView { info, bytes })
    }

    pub fn layer_tensor(&self, layer: usize, suffix: &str) -> Result<Qwen35TensorView<'a>, String> {
        self.tensor(&format!("blk.{layer}.{suffix}"))
    }
}

impl<'a> Qwen35TensorView<'a> {
    pub fn name(&self) -> &str {
        &self.info.name
    }

    pub fn dimensions(&self) -> &[u64] {
        &self.info.dimensions
    }

    pub fn ggml_type(&self) -> u32 {
        self.info.ggml_type
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }
}
