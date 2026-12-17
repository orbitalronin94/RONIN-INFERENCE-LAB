# Qwen3.5-4B execution map (pinned llama.cpp oracle)

Status: architecture source audit only. This document is a bring-up contract, not an implementation claim.

## Pinned inputs

- Model: `ggml-org/Qwen3.5-4B-GGUF`
- Revision: `8d43d97`
- File: `Qwen3.5-4B-Q4_K_M.gguf`
- SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`
- llama.cpp source: `756aea708a097e27c1aa437c4f1a2059c592ab8a`
- Primary graph source: `src/models/qwen35.cpp`

## Model-family facts established from the pinned source

- The Qwen3.5 graph is hybrid: each trunk layer selects either conventional full attention or recurrent linear attention (Gated DeltaNet).
- The recurrent/full-attention mask is read from `attention.recurrent_layers` when present. Only if that key is absent does this source fall back to `full_attention_interval=4`, marking layers recurrent except every fourth trunk layer. Ronin must read the actual GGUF metadata and must not silently assume the fallback pattern.
- The upstream model type dispatch classifies 32 layers with embedding width 2,560 as Qwen3.5 4B. This is a source-side classification condition; the actual file's metadata must still be asserted by the GGUF audit.
- Qwen3.5 uses dense SwiGLU FFN, not MoE FFN (`ffn_gate_inp == nullptr` is asserted).
- MTP/NextN layers, if present, are stored after trunk layers and are not executed in the ordinary main graph. The first Ronin generation path should intentionally exclude MTP, then document that scope.

## Main graph, in upstream execution order

1. Token embedding lookup: `token_embd.weight`.
2. Build hybrid memory inputs: attention KV cache plus recurrent convolution/SSM state.
3. For each trunk layer:
   - RMSNorm with `blk.{i}.attn_norm.weight`.
   - Dispatch by the actual recurrent-layer mask:
     - **Full-attention layer:** joint Q/G projection; split Q and gate; RMSNorm Q and K; reshape V; MRoPE Q/K; causal attention over KV memory; sigmoid gate multiply; output projection.
     - **Recurrent Gated DeltaNet layer:** QKV(+Z) projection (combined or separate tensor form); beta/alpha projection; sigmoid(beta); softplus(alpha + dt bias) × A parameter; update convolution state; causal depthwise SSM convolution; SiLU; split Q/K/V; L2-normalize Q/K; recurrent delta-rule attention/state update; RMSNorm gated by SiLU(Z); output projection.
   - Attention/linear-attention residual add.
   - RMSNorm with `blk.{i}.attn_post_norm.weight`.
   - Dense SwiGLU FFN: gate/up projections, SiLU gate multiplication, down projection.
   - FFN residual add.
4. Final RMSNorm: `output_norm.weight`.
5. LM head: `output.weight`, or tied `token_embd.weight` fallback if output tensor is absent.
6. Greedy argmax for the first parity milestone; sampling can follow after deterministic parity.

## Tensor families to inventory and bind

Common:
- `token_embd.weight`
- `output_norm.weight`
- optional `output.weight`

Every trunk layer:
- `blk.{i}.attn_norm.weight`
- `blk.{i}.attn_post_norm.weight`
- `blk.{i}.ffn_gate.weight`
- `blk.{i}.ffn_up.weight`
- `blk.{i}.ffn_down.weight`

Full-attention layers:
- Q/K/V projection tensors as resolved by upstream `create_tensor_qkv`
- `blk.{i}.attn_q_norm.weight`
- `blk.{i}.attn_k_norm.weight`
- `blk.{i}.attn_output.weight`

Recurrent layers:
- combined `blk.{i}.attn_qkvz.weight` or separate `attn_qkv` and `attn_gate` tensors
- `blk.{i}.ssm_conv1d.weight`
- `blk.{i}.ssm_dt.bias`
- `blk.{i}.ssm_a`
- combined `ssm_beta_alpha` or separate `ssm_beta` and `ssm_alpha`
- `blk.{i}.ssm_norm.weight`
- `blk.{i}.ssm_out.weight`

Names above describe upstream tensor roles; exact serialized names and shapes must be read from the pinned GGUF inventory, not inferred from these role labels.

## Required implementation order

1. Parse and assert all architecture metadata, including layer count, embedding width, head dimensions, RMS epsilon, RoPE sections, SSM dimensions, convolution width, and recurrent-layer mask.
2. Emit a machine-readable tensor inventory; assert every required tensor exists with the exact expected dimensions and supported GGML type.
3. Implement scalar FP32 reference operations for RMSNorm, projections, SiLU/Sigmoid/Softplus, RoPE, attention and the recurrent state update.
4. Validate each operation and each layer boundary against intermediate tensors from the pinned llama.cpp graph. Do not compare only final text.
5. Add Q4_K × Q8_K projection kernels only after the scalar layer path is correct.
6. Build one-token decode first, then prefill. Keep KV cache and recurrent state persistent between decode steps.
7. Only after full logits parity, run the fixed 50-prompt same-job A/B tournament against llama.cpp with identical runner, weights, tokenizer, prompts, sampling and thread count.

## Recurrent path: exact tensor/state contract from pinned graph

The pinned `src/models/qwen35.cpp` and `src/models/delta-net-base.cpp` establish the following order for each recurrent layer:

1. Project QKVZ (combined `wqkv_z` when present); split mixed QKV from Z.
2. Project beta and alpha. Apply sigmoid to beta; compute `gate = ssm_a * softplus(alpha + ssm_dt`.
3. Read the per-layer convolution history and recurrent state.
4. Concatenate the previous `kernel_size - 1` samples with the new QKV-mixed tokens, then run `ggml_ssm_conv` and SiLU.
5. Split convolved Q, K, V; L2-normalize Q and K.
6. Run `ggml_gated_delta_net_ext` in token order; each value head maps to query/key head `h % H_k`, and has its own `[S_v,S_v]` state.
7. Apply gated normalization using Z, then the recurrent output projection.

For this Qwen3.5-4B file, the expected recurrent dimensions are:

- (S_k=S_v=128), (H_k=16), (H_v=32), so each value head has an independent 128×128 FP32 state.
- Gate and beta each have one scalar per value head per token in the Qwen35 graph (the lower-level GGML operator also supports a vector gate).
- The convolution input width is (d_{inner} + 2 H_k S_k = 4096 + 4096 = 8192), with a four-tap kernel and three history values per channel.
- Convolution history is per recurrent layer and sequence; it must be updated from the concatenated history+new-token stream, not from post-SiLU outputs.
- Recurrent state is per recurrent layer, sequence and value head. The state matrix is transposed in the GGML kernel's contiguous layout.

Ronin now has scalar SSM-window and persistent multi-token convolution primitives, plus scalar and grouped multi-token Gated DeltaNet primitives. The grouped GDN implementation is currently being wired into a multi-token GGML differential harness; until that harness passes, it is not considered validated as a complete grouped operator. These primitives do not yet implement the projection, beta/alpha transforms, Q/K L2 norm, Z-gated normalization, state-cache/replay policy, or full recurrent layer.

## Current blockers

- The GGUF parser already retains all metadata and tensor descriptors in memory, but the current inspector prints only counts. The inspector is being extended to expose the exact metadata and tensor names/shapes needed for step 1–2.
- Ronin has not yet assembled the complete model graph: tokenizer/chat-template execution, quantized projections, Qwen35 recurrent-layer orchestration and cache/replay, full-attention path, FFN, output head, decode loop and fixed-holdout full-model A/B harness remain incomplete.
- The AVX2 Q4_K result is still a kernel diagnostic and is slower than pinned optimized GGML dispatch. It is not evidence of full-model acceleration.

## Upstream source landmarks

- `load_arch_hparams`: recurrent mask, SSM dimensions, model-family classification.
- `load_arch_tensors`: per-layer tensor roles and dimensions.
- `graph::graph`: hybrid layer dispatch, residual order, final norm and logits.
- `graph::build_layer_attn`: full-attention path and Q/K normalization, MRoPE, gate.
- `graph::build_layer_attn_linear`: QKVZ, beta/alpha, convolution state, recurrent attention, gated normalization.
- `graph::build_layer_ffn`: dense SwiGLU FFN.
