# Qwen3.5-4B execution map

Pinned target used by the engine audit:

- GGUF repository: `ggml-org/Qwen3.5-4B-GGUF`
- GGUF revision: `8d43d97`
- File: `Qwen3.5-4B-Q4_K_M.gguf`
- SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`
- llama.cpp oracle: `756aea708a097e27c1aa437c4f1a2059c592ab8a`

The dimensions below are the Qwen3.5-4B text trunk configuration. They are taken from the model's Qwen3.5 config and cross-checked against the pinned llama.cpp Qwen3.5 loader/graph. The GGUF inspector is being extended to print the actual metadata and tensor inventory from the exact quantized file; do not silently substitute config values from a different model revision.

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
