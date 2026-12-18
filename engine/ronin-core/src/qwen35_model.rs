//! First-token full Qwen3.5 model forward path.
//!
//! The complete 32-layer graph is executed for the first token (position zero).
//! The full-attention block currently relies on MRoPE's zero-position identity;
//! later-token RoPE and multi-token KV reads are not implemented yet.

use crate::qwen35_attention::forward_full_attention_layer_token;
use crate::qwen35_config::Qwen35Config;
use crate::qwen35_output::{greedy_token, output_logits_from_normalized, output_normalized_hidden, token_embedding};
use crate::qwen35_recurrent::forward_recurrent_layer_token;
use crate::qwen35_state::Qwen35SequenceState;
use crate::qwen35_tensors::Qwen35TensorStore;

#[derive(Debug)]
pub struct Qwen35ModelStep {
    /// Hidden vector after the final decoder block, before output RMSNorm.
    pub hidden: Vec<f32>,
    /// Hidden vector after the model's final RMSNorm, before the tied LM head.
    pub normalized_hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub next_token_id: u32,
}

pub fn forward_first_token(
    store: &Qwen35TensorStore<'_>,
    state: &mut Qwen35SequenceState,
    config: &Qwen35Config,
    token_id: u32,
) -> Result<Qwen35ModelStep, String> {
    if state.position != 0 {
        return Err("Qwen3.5 full-model forward currently supports the first token only".into());
    }
    if config.recurrent_layers.len() != config.block_count {
        return Err("Qwen3.5 recurrent mask length does not match block count".into());
    }
    let embedding_start = crate::profile::enabled().then(std::time::Instant::now);
    let mut hidden = token_embedding(store, config, token_id)?;
    if let Some(start) = embedding_start { crate::profile::record(crate::profile::EMBEDDING, start.elapsed()); }
    for layer_index in 0..config.block_count {
        let recurrent = config.recurrent_layers[layer_index];
        let layer_start = crate::profile::enabled().then(std::time::Instant::now);
        hidden = if recurrent {
            forward_recurrent_layer_token(store, state, config, layer_index, &hidden)?
        } else {
            forward_full_attention_layer_token(store, state, config, layer_index, &hidden)?
        };
        if let Some(start) = layer_start {
            crate::profile::record(
                if recurrent { crate::profile::LAYER_RECURRENT } else { crate::profile::LAYER_ATTENTION },
                start.elapsed(),
            );
        }
    }
    state.commit_token()?;
    let norm_start = crate::profile::enabled().then(std::time::Instant::now);
    let normalized_hidden = output_normalized_hidden(store, config, &hidden)?;
    if let Some(start) = norm_start { crate::profile::record(crate::profile::OUTPUT_NORM, start.elapsed()); }
    let head_start = crate::profile::enabled().then(std::time::Instant::now);
    let logits = output_logits_from_normalized(store, config, &normalized_hidden)?;
    let next_token_id = greedy_token(&logits)?;
    if let Some(start) = head_start { crate::profile::record(crate::profile::LM_HEAD, start.elapsed()); }
    Ok(Qwen35ModelStep { hidden, normalized_hidden, logits, next_token_id })
}
