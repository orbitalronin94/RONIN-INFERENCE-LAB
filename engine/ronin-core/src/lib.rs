//! Ronin's native CPU inference engine core.
//!
//! The crate starts with explicit format contracts. Parsing, mmap, kernels and
//! model execution are added in separate, independently testable milestones.

pub mod formats;
pub mod gguf;
pub mod q4k;
pub mod q8_0;
pub mod ops;
pub mod gated_delta_net;
pub mod ssm_conv;

pub const ENGINE_NAME: &str = "Ronin";
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
pub mod tokenizer;
pub mod chat_template;

pub mod qwen35_config;

pub mod qwen35_manifest;

pub mod qwen35_tensors;

pub mod qwen35_state;

pub mod qwen35_recurrent;

pub mod qwen35_output;

pub mod qwen35_attention;
pub mod qwen35_model;

pub mod profile;
