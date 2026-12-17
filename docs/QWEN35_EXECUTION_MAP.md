# Qwen3.5-4B execution map

Pinned target used by the engine audit:

- GGUF repository: `ggml-org/Qwen3.5-4B-GGUF`
- GGUF revision: `8d43d97`
- File: `Qwen3.5-4B-Q4_K_M.gguf`
- SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`
- llama.cpp oracle: `756aea708a097e27c1aa437c4f1a2059c592ab8a`

The dimensions below are now cross-checked against the actual pinned quantized GGUF metadata emitted by Ronin's parser (run 50028554193), and against the pinned llama.cpp Qwen3.5 loader/graph. The parser reports GGUF v3, 44 metadata entries, 426 tensors and 3,021,123,584 tensor bytes.

## Exact GGUF metadata

- `general.architecture`: `qwen35`; `general.name`: `Qwen3.5-4B`; size label: `4.2B`.
- `qwen35.block_count`: 32; `embedding_length`: 2,560; `feed_forward_length`: 9,216.
- `qwen35.ssm.inner_size`: 4,096; `ssm.state_size`: 128; `ssm.group_count`: 16; `ssm.time_step_rank`: 32; `ssm.conv_kernel`: 4.
- `qwen35.attention.recurrent_layers` explicitly marks layers 0,1,2 as recurrent and layer 3 as full attention, repeating every four layers through layer 31. This explicit 32-element mask is the runtime authority.
- `qwen35.rope.dimension_count`: 64; `rope.dimension_sections`: [11, 11, 10, 0]; `rope.freq_base`: 10,000,000.
- Tokenizer: `tokenizer.ggml.model=gpt2`, `tokenizer.ggml.pre=qwen35`; GGUF EOS token ID 248046, padding ID 248044, `add_bos_token=false`, `add_eos_token=false`. The chat template is stored in `tokenizer.chat_template`; use that exact template rather than substituting a Transformers default.
- Tensor inventory: 177 F32 tensors (GGML type 0), 152 Q8_0 tensors (type 8), 97 Q4_K tensors (type 12). All 426 tensor descriptors passed the parser audit.

## Trunk dimensions

| Property | Value |
|---|---:|
| Hidden size | 2,560 |
| Trunk layers | 32 |
| Vocabulary | 248,320 |
| Dense FFN intermediate | 9,216 |
| RMSNorm epsilon | 1e-6 |
| Attention heads | 16 |
| KV heads | 4 |
| Full-attention head dimension | 256 |
| Rotary dimension | 64 (partial rotary factor 0.25) |
| Linear-attention key heads | 16 |
| Linear-attention value heads | 32 |
| Linear key/value head dimension | 128 |
| Linear convolution kernel | 4 |
| Native context | 262,144 |
| Embedding/output | tied |

## Exact layer schedule (zero-based)

The model repeats `linear, linear, linear, full` eight times:

- Full attention: layers 3, 7, 11, 15, 19, 23, 27, 31.
- Gated DeltaNet / linear attention: all other trunk layers (24 layers).

Do not implement this as a conventional 32-layer Transformer. The layer mask is part of the model contract and must be loaded from GGUF metadata when present, with the pinned upstream fallback interval only when the explicit mask is absent.

## Linear-attention layer shape

From the pinned llama.cpp `qwen35.cpp` graph:

- key dimension = 128 × 16 = 2,048.
- value dimension = 128 × 32 = 4,096.
- mixed QKV projection output = 2 × 2,048 + 4,096 = 8,192.
- separate gate projection output = 4,096 (or fused QKVZ output = 12,288).
- convolution channels = 8,192; kernel width = 4.
- beta and alpha each have 32 value-head lanes.
- recurrent matrix state per sequence and recurrent layer has 32 × 128 × 128 float elements (2 MiB in f32).
- output projection maps 4,096 back to 2,560.
- QKV convolution, SiLU, gated-delta recurrence, per-head normalization/gating, output projection and recurrent-state update must follow the pinned graph order.

State size above is only the matrix state; convolution history and other runtime buffers are additional and must be derived from the exact upstream state builder rather than guessed.

## Full-attention layer shape

- Q projection emits query plus output gate: 2 × (16 × 256) = 8,192.
- K and V each use 4 × 256 = 1,024 channels.
- Q/K RMS normalization is applied before MRoPE.
- MRoPE uses the configured three spatial/temporal sections; the GGUF representation may expose four section slots, so preserve the exact loader mapping.
- Causal GQA attention uses 16 Q heads over 4 KV heads, then sigmoid gate, output projection back to 2,560.
- KV cache must be maintained only for full-attention layers.

## Per-layer residual/FFN order

For each trunk layer, mirror the pinned graph:

1. RMSNorm input.
2. Select linear-attention recurrent path or full-attention path according to the layer mask.
3. Add attention/linear-attention output to the original layer input.
4. RMSNorm post-attention residual.
5. Dense SwiGLU FFN (gate/up/down; intermediate 9,216).
6. Add FFN output to the saved post-attention residual.

After layer 31: final RMSNorm, tied embedding/output projection, logits.

## Observed tensor layout

The real GGUF confirms the format split that drives kernel priorities:

- Recurrent layers store `attn_qkv.weight` (2,560 × 8,192), `attn_gate.weight` (2,560 × 4,096), `ssm_alpha/beta.weight` (2,560 × 32) and `ssm_out.weight` (4,096 × 2,560) as Q8_0. Norms, convolution weights, `ssm_a`, and `ssm_dt` are F32.
- Full-attention layers store Q (2,560 × 8,192), K/V (2,560 × 1,024) and output (4,096 × 2,560) as Q8_0; Q/K norm weights and layer norms are F32.
- All three dense FFN matrices are Q4_K: gate/up (2,560 × 9,216), down (9,216 × 2,560).

This means Q8_0 is not a peripheral format: it is used across the attention and DeltaNet projection path, while Q4_K dominates the dense FFN matrices. Both paths need compiled-GGML differential validation before layer execution.

## Runtime order to implement and validate

1. GGUF metadata and tensor manifest, including explicit recurrent-layer mask.
2. Tokenizer and chat template from the pinned GGUF metadata.
3. Scalar F32 primitives and quantized Q8_0/Q4_K/Q8_K block primitives.
4. Embedding lookup and one projection, validated against llama.cpp callback tensors.
5. RMSNorm + SwiGLU and one FFN block, compare each intermediate tensor.
6. One full-attention block including GQA, Q/K norm and MRoPE.
7. One Gated DeltaNet block including convolution and recurrent-state transition.
8. Complete 32-layer prefill and single-token decode, compare logits and greedy token IDs.
9. Full generation CLI, then same-job alternating A/B on identical pinned model, tokenizer, prompts, runner and thread count.

The first complete engine target is text generation from the pinned GGUF. Vision tower and MTP/NextN draft execution are outside this first parity gate; tied text embeddings and the standard greedy output path are not optional.

## Correctness/performance gate

No full-model performance claim until:
- all 32 trunk layers execute in Ronin;
- tokenization and prompt formatting match;
- intermediate tensors and final logits meet declared tolerances against the pinned llama.cpp oracle;
- greedy token IDs match on the fixed prompt set;
- same-runner, same-job paired runs show at least 1.10× llama.cpp end-to-end generation throughput without quality regression.

Kernel-only measurements remain diagnostic.


## Implemented bring-up since the initial map (2026-12-17)

- `Qwen35Config` now reads and validates the real GGUF architecture dimensions, explicit 32-layer recurrent mask, attention head counts, SSM dimensions and paired MRoPE sections.
- `Qwen35Manifest` checks the full expected tensor inventory, shape and GGML type: 426 descriptors, 24 recurrent layers, 8 full-attention layers, tied token embedding/output contract.
- `Qwen35TensorStore` provides named, read-only mmap-backed tensor byte views after manifest validation. The real-model smoke audit accesses the embedding matrix, layer-0 recurrent QKV projection and layer-3 full-attention Q projection without copying payload bytes.
- The text-only chat-template renderer and executable GPT-2/Qwen35 BPE tokenizer are implemented, but exact token-ID parity against pinned llama.cpp is not yet established. A 12-case multilingual differential workflow is in progress.
- No layer graph, complete prefill/decode, logits parity, generation CLI or full-model performance result exists yet. The next graph milestone must bind and execute one full recurrent or full-attention block with intermediate tensor comparisons before attempting all 32 layers.


## Tokenizer differential result (2026-12-17)

Pinned real-model workflow [50162181540](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50162181540) passed exact token-ID comparison against the pinned llama.cpp C API for all 12 multilingual cases (`add_special=false, parse_special=true`). The same run passed the real-GGUF config/manifest, mmap tensor-view and text prompt encode/decode smoke checks. This establishes exact token IDs on the declared corpus, not exhaustive tokenizer correctness or chat-template Jinja parity.
