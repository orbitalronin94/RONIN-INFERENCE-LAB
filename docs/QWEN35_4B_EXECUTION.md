# Qwen3.5-4B native execution target

**Decision:** RoninCPU's first complete model target is the pinned Qwen3.5-4B Q4_K_M GGUF already used by the full-model llama.cpp baseline. We are not inserting a smaller Qwen3 model as a prerequisite.

## Frozen artifact

| Field | Value |
|---|---|
| Repository | `ggml-org/Qwen3.5-4B-GGUF` |
| Revision | `8d43d97` |
| File | `Qwen3.5-4B-Q4_K_M.gguf` |
| SHA-256 | `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` |
| Format | GGUF v3, Q4_K_M mixed tensor types |
| Language backbone | 32-layer Qwen3.5 hybrid decoder |
| Initial scope | Text-only, batch 1, context 2,048, CPU |

The same artifact has a persistent llama.cpp baseline in [LLAMA_SERVER_FULL_HOLDOUT.md](LLAMA_SERVER_FULL_HOLDOUT.md): AMD EPYC 7763, four logical CPUs, four threads, 50 prompts, median 18.90 prefill tok/s, 9.09 decode tok/s, 2.29 s TTFT and 11.46 GiB peak RSS. Those are reference numbers only; RoninCPU has not generated a token with this model yet.

## Architecture contract

Qwen3.5-4B is not a stack of 32 ordinary softmax-attention blocks. Its language backbone has a repeating 3:1 hybrid schedule:

- 24 Gated DeltaNet / recurrent linear-attention blocks.
- 8 gated full-attention blocks (every fourth layer).
- SwiGLU feed-forward network in all 32 blocks.
- Hidden width 2,560; FFN width 9,216; vocabulary 248,320.
- Full attention: 16 query heads, 4 KV heads, head dimension 256.
- Partial multimodal RoPE: 64 rotary dimensions, base 10,000,000.
- RMSNorm epsilon 1e-6.
- DeltaNet: convolution kernel 4; state/head dimension 128; 16 key groups; 32 value/time-step heads; inner width 4,096.
- Token embedding and LM head are tied; when `output.weight` is absent, logits use the embedding matrix.
- The GGUF target is text inference. Vision tower/projector and MTP are outside the first execution milestone.

The exact GGUF metadata and tensor names are validated by `runtime/ronin_cpu/qwen35_gguf_inspect.cpp` and the `test-qwen35-4b-gguf.yml` workflow. The inspector is a loader-contract gate, not an inference engine.

## Execution work, in dependency order

### 1. GGUF model loader
- Parse architecture metadata, tokenizer arrays/chat template and tensor descriptors.
- Validate all required per-layer tensors and dimensions before allocating runtime state.
- Map weight payloads read-only; preserve Q4_K/Q6_K/F32/F16/BF16 types and reject unsupported types explicitly.
- Build a named tensor registry; never infer a tensor's meaning from its position in the file.
- Reuse the prepared row-major Q4_K path only where the tensor layout and operator contract match. Keep other quant types on validated fallbacks.

### 2. Shared operators
- Embedding gather and tied output projection.
- Quantized matrix-vector / matrix-matrix dispatch, with F32/F16/BF16 support for non-Q4_K tensors.
- RMSNorm, SiLU/SwiGLU, elementwise gates, reductions and shape/stride checks.
- Every operator gets scalar reference tests and pinned GGML parity before SIMD tuning.

### 3. Gated DeltaNet recurrent block
- Input projections for Q/K/V and gate, plus beta/alpha parameters.
- Causal depthwise convolution with a four-token per-sequence history.
- Per-head Q/K normalization and the gated delta-rule recurrent state update.
- Output normalization/gating and output projection.
- Persistent state is per sequence and per recurrent layer; reset, fork, cancellation and sequence reuse must be explicit.
- Validate token-by-token state evolution and full-prefill versus cached decode.

### 4. Gated full-attention block
- Q/K/V projections and Q/K normalization.
- Partial MRoPE, causal GQA attention and attention output gate.
- KV cache only for the eight full-attention layers; correct positions, masks, sequence boundaries and cache reset.
- Validate prefill and incremental decode against the pinned reference.

### 5. Hybrid graph and logits
- Compose the 32 blocks in the metadata-defined order, then final RMSNorm and tied embedding projection.
- Compare each block output, recurrent state, attention output and final logits against llama.cpp.
- Require greedy next-token agreement on deterministic prompts before throughput measurements.

### 6. Runtime and full-model benchmark
- Tokenizer and embedded chat template; deterministic sampling and stop-token handling.
- Batch-1 CLI first, bounded context/memory and diagnostics.
- Same 50-prompt holdout, same model SHA, same CPU/threads/context/output cap and same runner family as llama.cpp.
- Three independent runs; report load time, TTFT, prefill/decode tok/s, p50/p90 request latency, peak RSS, failures and output-quality score.

## Current implementation state

- GGUF v2/v3 reader, read-only mmap TensorViews and Q4_K packing prototype exist.
- Real Qwen3.5-4B Q4_K layer benchmark exists for `blk.0.ffn_down.weight`; full-row prepared AVX2 has beaten pinned GGML x86 on three independent 4-vCPU runners with parity.
- Direct row-major mmap preparation avoids the previous block-major intermediate and transpose. It retains a 13.64 MB prepared copy for this tensor.
- Model-specific metadata/tensor contract inspector and real-file CI gate pass on the pinned 3,032,091,584-byte GGUF (Actions 48373274202): 426 tensors, 32 FFN blocks, 24 DeltaNet QKV layers and 8 full-attention Q layers; exact metadata contract and SHA-256 verified.
- Scalar RMSNorm, SwiGLU, causal depthwise Conv1D state-step and one-token Gated DeltaNet recurrence now exist. Strict-warning CPU CI passed hand-computed numerical and argument tests (Actions 48373995516). The recurrence contract takes already-expanded per-value-head Q/K, L2-normalized Q/K, log-domain decay and sigmoid beta; its state is `[value_head][key_dim][value_dim]`. These are scalar reference operators, not yet integrated into a model graph or compared against captured llama.cpp intermediates.
- Tensor graph, DeltaNet, full-attention execution, tokenizer integration and RoninCPU end-to-end generation remain unimplemented.

**No end-to-end speedup is claimed until RoninCPU actually loads this artifact, produces matching logits/tokens and completes the identical holdout.**


## Milestone: zero-copy model registry (2026-12-09)

The first model-specific loader is now implemented in `runtime/ronin_cpu/qwen35_model.{h,cpp}`.

- Parses the pinned Qwen3.5 GGUF header and validates the frozen 32-layer / 2560-hidden / 9216-FFN architecture contract.
- Opens the original GGUF read-only with `mmap(MAP_PRIVATE)`.
- Creates an O(1) name-to-`TensorView` registry for all 426 descriptors. The registry stores pointers into the mapped file; it does not copy, transpose, or dequantize tensor payloads.
- Checks registry completeness and overflow-safe aggregate payload accounting.
- The smoke executable probes token embeddings, first/last FFN-down matrices, and output norm through the registry.

**Real GitHub Actions validation:** run 48376080236 passed on the pinned 3,032,091,584-byte Q4_K_M model. Artifact report:

```text
model_tensor_registry=426
model_mmap_payload_bytes=3021123584
embedding_type=12
first_ffn_down_bytes=13271040
last_ffn_down_bytes=13271040
output_norm_bytes=10240
qwen35_zero_copy_model_load=PASS
```

This is a genuine GGUF loader and tensor registry, not a forward pass. It proves that the complete quantized model is addressable through zero-copy views. Next implementation gate: Q4_K x Q8_K projection execution against this registry, followed by one complete hybrid block with numerical parity checks.


## Milestone: first real Q4_K projection (2026-12-09)

Added `qwen35_q4k_projection.{h,cpp}`: a GGUF Q4_K `[K,N]` by F32-vector projection. It quantizes the activation vector to Q8_K once, then computes each row with a full-row AVX2/FMA kernel where supported and a scalar reference/fallback otherwise. It reads the Q4_K blocks directly from the mmap TensorView; there is no per-weight repack or model-sized prepared copy.

Validation in Actions **48377287887 — PASS**:

- Strict-warning compilation of the model loader and projection kernel.
- Synthetic Q4_K matrix test: scalar and runtime-dispatched SIMD outputs agree within the defined tolerance.
- Real pinned model: `blk.0.ffn_down.weight`, shape `[9216, 2560]`, 13,271,040 bytes, executed from the model's zero-copy registry with deterministic synthetic activations; all 2,560 outputs are finite.
- Real-model projection checksum: `-39.7158`.
- Test artifact: `ronincpu-qwen35-4b-architecture-contract`, run 48377287887.

This is the first actual model-weight matrix operation in RoninCPU. It is still one projection, not a complete FFN, attention/DeltaNet block, token prefill, or text generation. Next: benchmark this projection on the runner, add the other matrix storage formats present in the file (Q8_0 and F32), then assemble a complete FFN subgraph and compare layer outputs against a pinned reference.


### First projection timing

Actions **48377725323 — PASS** measured the real `blk.0.ffn_down.weight` projection on the hosted CPU runner with seven repetitions, deterministic synthetic F32 activations, and scalar-vs-automatic parity:

| Path | Median |
|---|---:|
| Runtime-dispatched path (AVX2/FMA where supported) | 2.2725 ms |
| Scalar reference | 3.3894 ms |
| Scalar / automatic | **1.4915×** |

This is a same-runner kernel comparison, not a llama.cpp comparison and not model tokens/s. It excludes tokenizer, attention/DeltaNet, residual graph, prefill/decode scheduling and end-to-end generation. It confirms the runtime path executes the real Q4_K matrix faster than its own scalar fallback.


## Milestone: complete Qwen3.5 FFN subgraph (2026-12-09)

Added `qwen35_ffn.{h,cpp}`. It now executes the full post-attention FFN path using real layer-0 weights:

1. RMSNorm with `blk.0.post_attention_norm.weight` (F32).
2. `blk.0.ffn_gate.weight` and `blk.0.ffn_up.weight` (Q4_K) projections.
3. SwiGLU.
4. `blk.0.ffn_down.weight` (Q4_K) projection.
5. Residual add.

Actions **48378681783 — PASS** compiled the loader, Q4_K kernel and FFN with `-Wall -Wextra -Werror`, then ran the subgraph against the pinned model's actual tensors. Automatic and forced-scalar outputs passed parity for all 2,560 output elements and were finite.

Runner: **AMD EPYC 9V74 80-Core Processor**, 4 visible CPUs (2 cores / 4 threads in the VM).

| Real layer-0 operation | Automatic path | Scalar path | Scalar / automatic |
|---|---:|---:|---:|
| Q4_K `ffn_down` projection | 2.2651 ms | 3.5506 ms | 1.5675× |
| Full FFN subgraph | **6.7561 ms** | 9.9796 ms | **1.4771×** |

Full FFN timing uses five repetitions. Projection timing uses seven. Deterministic synthetic activations feed the real weights. FFN checksum: `275.9607`.

This is a complete FFN subgraph, not a complete transformer block: attention/DeltaNet, their residual path, hybrid cache/state, full graph scheduling, tokenizer and generation are still missing. The next step is to implement the Q8_0 and F32 linear paths that the tensor inventory shows are used by attention and recurrent projections, then connect a complete Gated-DeltaNet block.


## Milestone: all three matrix storage formats dispatched

Added `qwen35_linear.{h,cpp}`, a single `linear_f32` dispatcher for the three matrix formats found in the pinned Qwen3.5-4B GGUF:

| GGML type | Tensor count | Runtime path |
|---|---:|---|
| F32 (0) | 177 | AVX2/FMA dot with scalar fallback |
| Q8_0 (8) | 152 | direct block dequantized dot with AVX2/FMA and scalar fallback |
| Q4_K (12) | 97 | Q8_K activation quantization + full-row AVX2/FMA and scalar fallback |

Actions **48379400035 — PASS** compiled the new dispatcher and verified Q8_0 and F32 automatic-vs-scalar parity on deterministic matrices. The real layer-0 FFN now routes through the generic dispatcher rather than calling the Q4_K kernel directly. The pinned real model still passes the complete FFN smoke and scalar/automatic parity checks.

This closes the matrix-format gap for the current model's inventory. Next: use the Q8_0/F32 paths to build the complete Gated DeltaNet recurrent block, including the 8,192-channel causal convolution, per-head alpha/beta gates, repeated and L2-normalized Q/K, recurrent state update, gated RMSNorm and output projection.


## Milestone: complete recurrent decoder block (Gated DeltaNet + FFN)

Added `qwen35_recurrent_layer.{h,cpp}`. It now executes one token through a complete recurrent layer using the pinned model's real tensors and persistent state:

1. `attn_norm` RMSNorm.
2. Q8_0 projections for QKV-mix, output gate `z`, alpha and beta.
3. Per-channel causal depthwise convolution with kernel 4; the 3-token raw-input history is kept in `Qwen35RecurrentState`.
4. SiLU on the convolution output; split Q/K/V into 16 key heads and 32 value heads.
5. Interleave-repeat Q/K from 16 to 32 heads and apply the Qwen GDN L2 normalization `x / sqrt(sum(x*x) + eps)`.
6. `beta = sigmoid(beta_projection)`; `gate = ssm_a * softplus(alpha_projection + ssm_dt)`.
7. Gated DeltaNet recurrent state update (32 heads, 128x128 state per head).
8. Per-head RMSNorm gated by `SiLU(z)`, then Q8_0 `ssm_out` projection.
9. Attention residual, then the already validated post-attention FFN subgraph and its residual.

The arithmetic and tensor ordering follow the Qwen3.5 graph in llama.cpp: [qwen35.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp), [models.h GDN L2 norm](https://github.com/ggml-org/llama.cpp/blob/master/src/models/models.h), and [delta-net-base.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/delta-net-base.cpp).

Actions **48380529304 — PASS** compiled the full block and ran it with actual layer-0 weights. It processed two sequential synthetic tokens from zero state, compared automatic and forced-scalar outputs, then compared both convolution history and the full 524,288-float DeltaNet state. All parity and finite-output checks passed.

Runner timings for one recurrent-layer token step (including its FFN), three repetitions:

| 4-vCPU runner | Automatic path | Scalar path | Scalar / automatic |
|---|---:|---:|---:|
| AMD EPYC 9V74 | 17.6787 ms | 48.4811 ms | 2.7423× |
| AMD EPYC 7763 | 22.9880 ms | 59.3257 ms | 2.5807× |

These are single-layer, same-runtime scalar-vs-automatic comparisons, not llama.cpp comparisons and not whole-model tokens/s. The benchmark includes state reset; the separate two-token test verifies persistent state across consecutive steps.

**Remaining major execution block:** the eight full-attention layers (Q+gate projection, Q/K RMSNorm, partial MRoPE, GQA, KV cache, output gate and projection). After that: compose the 32-layer hybrid graph, add tokenizer/logits/sampling, then run the 50-question holdout against llama.cpp.


## Milestone: first real recurrent decoder block

The new `qwen35_recurrent_layer.{h,cpp}` now executes a complete one-token recurrent decoder block for layers 0–2, 4–6, etc., using the pinned Q4_K_M GGUF and its mapped tensor views:

1. attention RMSNorm;
2. QKV, Z, alpha and beta projections;
3. causal depthwise convolution with persistent 3-token history and SiLU;
4. Q/K L2 normalization and 16-to-32 key-head repeat;
5. per-value-head decay `ssm_a * softplus(alpha + ssm_dt)` and sigmoid beta;
6. Gated DeltaNet state decay, delta correction and output;
7. per-head RMSNorm gated by SiLU(Z);
8. SSM output projection and attention residual;
9. post-attention RMSNorm, SwiGLU FFN and FFN residual.

The smoke test advances **two consecutive tokens** through the same recurrent state and checks both output and the complete convolution/recurrent states against the scalar path. The timed test then compares automatic AVX2/FMA dispatch with scalar execution on identical real weights.

**Actions 48380529304 — PASS**, AMD EPYC 7763, 4 vCPU:
- recurrent block automatic median: **22.9880 ms/token**;
- scalar median: **59.3257 ms/token**;
- scalar / automatic: **2.5807×**;
- 3 timed repetitions, plus two-token stateful parity.

This is a real single recurrent block, not full-model generation and not yet a comparison against llama.cpp's intermediate tensors. Scalar/SIMD parity proves both dispatch paths agree; the next correctness gate is layer-by-layer numerical comparison with an upstream reference. The result is a useful first decode-step component, but it must not be extrapolated to end-to-end tokens/s.


### Reference-alignment correction (before expanding to attention)

A source audit against the pinned llama.cpp / GGML implementation caught two details that scalar-vs-SIMD parity alone cannot detect:
- GDN queries are scaled by `1 / sqrt(S_v)` after L2 normalization.
- GGML maps value head `h` to key head `h % H_k`. With 32 value heads and 16 key heads, the 16-key-head sequence is tiled twice; it is **not** `repeat_interleave`.

The head mapping is now aligned with the actual GGML CPU kernel. The earlier GDN timings are pre-reference-correction and must not be used as current results. The next parity run checks the corrected implementation against llama.cpp logits.


### Corrected Gated DeltaNet benchmark

The reference-aligned implementation passed the next real-GGUF smoke run, **Actions 48381528450 — PASS**. On the hosted Intel Xeon 6975P-C (4 vCPU):
- corrected recurrent block automatic median: **29.4913 ms/token**;
- scalar median: **47.7338 ms/token**;
- scalar / automatic: **1.6186×**;
- three timed repetitions; two-token output and state parity passed.

This replaces the pre-audit timing above. The difference is expected: the query scaling and grouped-head mapping were fixed to match the upstream Transformers recurrence. This remains a one-layer measurement, not full-model decode throughput.


## Milestone: first real full-attention decoder block

Added `qwen35_attention_layer.{h,cpp}` and extended the real-model smoke test to execute layer 3 (first full-attention layer) with a persistent KV cache:

1. attention RMSNorm;
2. fused per-head Q/G projection split (Qwen packing is `[Q_head | gate_head]` for each head);
3. Q/K per-head RMSNorm;
4. partial text RoPE over the first 64 of 256 head dimensions;
5. GQA with 16 query heads and 4 KV heads, causal softmax and append-only KV cache;
6. sigmoid query gate, output projection and attention residual;
7. post-attention RMSNorm, SwiGLU FFN and FFN residual.

**Actions 48381779135 — PASS**, AMD EPYC 7763 (4 vCPU):
- full-attention block automatic median: **19.6947 ms/token**;
- scalar median: **51.6858 ms/token**;
- scalar / automatic: **2.6244×**;
- 3 timed repetitions; two-token output parity and KV cache shape checks passed.

The same run measured the corrected recurrent block at 22.8555 ms automatic vs 59.0264 ms scalar (2.5826×). These are independent single-block timings with synthetic hidden-state inputs and real mapped weights. They are not end-to-end generation or a 32-layer model benchmark.

### Current correctness boundary

The 24 recurrent and 8 full-attention block paths now have a real-GGUF execution smoke path. The current parity assertions compare scalar and automatic kernel dispatch, not independent upstream hidden-state tensors. Remaining work before calling the model executable: establish numerical parity against llama.cpp/Hugging Face at intermediate tensors; chain all 32 blocks with separate per-layer states; add token embedding, final norm and tied output head; load tokenizer/chat template; implement logits/sampling and run the 50-prompt holdout against llama.cpp.


### GGUF normalization convention

The runtime applies `rms_norm_f32(x, weight)` as a direct multiply by the stored GGUF vector. This is intentional: Qwen3.5's HF RMSNorm is zero-centered (`x * (1 + w_hf)`), while llama.cpp's GGUF conversion stores the shifted scale in the GGUF norm tensor. Applying another `+1` in Ronin would double-shift the scale. The Gated DeltaNet `ssm_norm.weight` is a separate, non-zero-centered gated norm and is also multiplied directly before SiLU(Z).


## Milestone: one full 32-layer token forward

Added `qwen35_session.{h,cpp}`. It now:
- dequantizes one Q4_K token-embedding row directly from the mapped GGUF;
- dispatches all 24 recurrent and 8 full-attention layers in architecture order, with persistent per-layer recurrent and KV state;
- applies the final RMSNorm;
- uses the tied Q4_K token-embedding matrix as the output head and computes all 248,320 logits.

**Actions 48382488322 — PASS**, AMD EPYC 9V74 (4 vCPU): token ID 1 traversed all 32 blocks and produced 248,320 finite logits in **883.027 ms**. Argmax token ID: 198. This is a raw-token forward pass, not tokenized text generation; the one-token result does not yet establish model quality or numerical equivalence to llama.cpp.

A second-token test is being added now to exercise the complete hybrid state across consecutive full-model forwards. The next correctness gate is direct logit comparison with the pinned llama.cpp implementation.


### Two-token full-model state validation

**Actions 48383511619 — PASS**, AMD EPYC 9V74 (4 vCPU): the same session advanced token IDs 1 then 2 through all 32 blocks without resetting recurrent or attention state. Both forwards returned all 248,320 finite logits.
- First token: **867.674 ms**.
- Second stateful decode token: **751.167 ms**.
- Both output argmax IDs were 198 for this synthetic two-token input.

The second token is faster because the model's mmap pages and kernels are warm. These are raw token IDs, not a natural-language prompt. The roughly 1.33 tokens/s decode-step rate is an initial baseline for this implementation, not a claimed win over llama.cpp. The direct two-token logit parity workflow against pinned llama.cpp is now being brought online.


### Second GGML audit: superseded GDN and full-forward figures

The first GDN reference correction still used the wrong key-head mapping. Direct inspection of the pinned GGML CPU kernel showed `iq1 = iv1 % H_k`; the runtime now matches that exact modulo/tiled mapping. Therefore:
- the 29.4913 ms / 1.6186× GDN timing from Actions 48381528450 is superseded;
- the 867.674 ms and 751.167 ms full-model token timings from Actions 48383511619 are also superseded because they used the wrong GDN head map;
- the standalone full-attention microbenchmark remains valid.

The reference-parity gate is being rerun with the corrected mapping. This is precisely why the project requires direct logits comparison before accepting end-to-end performance numbers.


## Milestone: first two-token logits agreement with llama.cpp

After correcting GDN's value-head mapping to GGML's `h % H_k`, **Actions 48384744393 — PASS** compared the complete Ronin forward path with llama.cpp commit `756aea708a097e27c1aa437c4f1a2059c592ab8a`, using the same pinned Qwen3.5-4B Q4_K_M GGUF on AMD EPYC 9V45 (4 vCPU).

| Raw token | Max absolute logit error | MAE | RMSE | Top-1 |
|---|---:|---:|---:|---|
| 1 | 0.5596 | 0.0889 | 0.1108 | Match (198) |
| 2 | 0.3485 | 0.0595 | 0.0747 | Match (220) |

Both tokens now select the same top-1 token as llama.cpp. This is a strong functional checkpoint, but not bitwise parity: non-zero logit differences remain and need to be characterized. The next comparison runs both Ronin scalar and AVX2/FMA paths against the same reference to separate kernel-rounding effects from shared graph/math differences. No full throughput claim against llama.cpp is made yet.


## Milestone: first full 32-layer raw-token forward

The session now chains all 32 real Qwen3.5 blocks in model order:
- layers 0–2, 4–6, ...: 24 stateful Gated DeltaNet blocks;
- layers 3, 7, ...: 8 causal GQA full-attention blocks with independent KV caches;
- final RMSNorm and tied Q4_K embedding/output projection.

It accepts a token ID, updates each layer's state, and emits all 248,320 logits. The first comparison workflow runs two consecutive raw token IDs through Ronin and pinned llama.cpp on the same Q4_K_M file.

### Q8_0 arithmetic aligned to GGML

The real GGUF inventory includes 152 Q8_0 matrices. Ronin previously multiplied dequantized Q8_0 weights directly by F32 activations, whereas llama.cpp quantizes the activation row to Q8_0 first. The dispatcher now mirrors that path:
- 32-element activation blocks;
- FP16-rounded activation scale;
- round-to-nearest-away-from-zero Q8 values, matching GGML's Q8_0 quantizer;
- integer Q8×Q8 dot followed by the two FP16 scales;
- AVX2 integer-dot implementation with scalar fallback.

**Actions 48386858724 — PASS**, pinned llama.cpp commit `756aea708a097e27c1aa437c4f1a2059c592ab8a`, AMD EPYC 9V45, 4 vCPU:
- token 1 automatic MAE: 0.0888853 → **0.0672261** (24.4% reduction);
- token 2 automatic MAE: 0.0594716 → **0.0584356**;
- top-1 IDs match for both tokens (198 and 220).
- scalar path also matches top-1 (token 1 MAE 0.0787201; token 2 MAE 0.0572525).

This is evidence that matching the reference's activation quantization reduces drift. It is not bitwise parity, and two-token top-1 agreement is not a quality evaluation.

### Numerical diagnostics in progress

The reference harness now also asks llama.cpp for the final normalized hidden vector and compares it with Ronin's final normalized hidden state before the tied output head. This separates hidden-state drift from output-projection drift. The diagnostic run is pending; its result must be recorded before deciding the next numerical fix.

**Boundary:** full raw-token forward + logits exists. Text tokenizer/BPE, Qwen chat template, greedy/sampling loop, streaming CLI, prefill batching, and the 50-question holdout against llama.cpp are still outstanding. No end-to-end tokens/s result has been measured.


The final-hidden diagnostic completed in **Actions 48387188710 — PASS**:
- token 1 automatic hidden-state MAE **0.0989721**, RMSE 0.129438;
- token 2 automatic hidden-state MAE **0.0716148**, RMSE 0.096240.
The corresponding logit MAEs were 0.0672261 and 0.0584356. Since the hidden-state error is larger than the logit error, the dominant remaining mismatch is upstream of the tied output head.

The next diagnostic enables llama.cpp's per-layer input-embedding capture for all 32 layers and compares those vectors against Ronin's captured layer inputs. This should identify the first layer where the hidden state diverges, rather than guessing which operator is responsible.


## Numerical reference trace: first 2 tokens vs llama.cpp

**Actions 48389145360 — PASS**, pinned llama.cpp commit `756aea708a097e27c1aa437c4f1a2059c592ab8a`, exact Qwen3.5-4B Q4_K_M hash, 4-vCPU GitHub runner. The harness now records the hidden-state input to each of the 32 blocks, plus final hidden and logits, for automatic and scalar Ronin paths.

Observed:
- Both tokens retain the same greedy top-1 as llama.cpp (token IDs 198 and 220).
- Token 1 logits: MAE 0.06526, RMSE 0.08236, max abs 0.38085; final hidden MAE 0.10151.
- Token 2 logits: MAE 0.06198, RMSE 0.07966, max abs 0.52776; final hidden MAE 0.08134.
- Error is small in early blocks and grows through depth. At token 1, hidden-input MAE is 0 at layer 0, 0.000586 at layer 2, 0.008568 at layer 22, and 0.033778 at layer 31. At token 2, layer 31 MAE is 0.024303.

Interpretation: this proves a functioning full 32-layer token-forward path and top-1 agreement for this two-token probe, **not** numerical equivalence. The layer trace makes the accumulating drift measurable; next work is to add true text-tokenized prompt/greedy-decode tests and then isolate recurrent/attention/quantized-GEMV error by intermediate activation. Do not extrapolate these two tokens to a 50-question quality result or a tokens/s win.


## Real text prompt and autoregressive greedy decode

**Actions 48391449189 — PASS**, exact Qwen3.5-4B Q4_K_M and pinned llama.cpp reference, AMD EPYC 9V74, 4 visible vCPU.

The harness now tokenizes the actual text `The capital of France is` with the model's own llama.cpp vocabulary (5 prompt tokens), feeds each token through both complete 32-layer runtimes, then performs four greedy autoregressive steps. Each selected Ronin token is checked against llama.cpp before being fed back into both sessions.

- All 5 prompt-token top-1 predictions matched llama.cpp.
- All 4 generated greedy token IDs matched in sequence: `11751, 13, 198, 32`.
- Greedy decode gate: **PASS**, 4/4 generated tokens.
- Prompt-token logits MAE averaged **0.06073** across the 5 positions (max 0.07271).
- Generated-step logits MAE averaged **0.06377** across the 4 steps (max 0.09518).

This is the first actual text-prompt + autoregressive-generation agreement, rather than a synthetic token-ID probe. It still demonstrates top-1 agreement only, not logit parity: the MAE remains measurable and the generated text has not yet been assessed for answer quality. The next gates are Spanish/multilingual prompts, a 50-question holdout, generated-text comparison, and end-to-end decode throughput against llama.cpp on the same runner.
