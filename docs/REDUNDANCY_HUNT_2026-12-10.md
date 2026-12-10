# Redundancy hunt — full-model CPU inference

**Date:** 2026-12-10  
**Source pin:** `ggml-org/llama.cpp@756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Target:** Qwen3.5-4B Q4_K_M, 4-thread GitHub-hosted CPU runner  
**Status:** source audit started; no optimization claimed or merged.

## Objective

Find work that the complete execution path performs more than once even though the same input or intermediate could safely be reused. Prefer eliminating conversion, memory traffic, or repeated activation loads over hand-tuning an already optimized instruction sequence.

The control remains pristine llama.cpp. Each candidate must be an isolated patch and pass the same 50-prompt paired full-model gate. A source-level suspicion is not evidence of a speedup.

## Confirmed source facts at the pinned revision

### 1. Q4_K dot products use Q8_K activations

In `ggml/src/ggml-cpu/ggml-cpu.c`, the CPU traits for `GGML_TYPE_Q4_K` select:

- `ggml_vec_dot_q4_K_q8_K`;
- `GGML_TYPE_Q8_K` as the dot-product input type;
- `nrows = 1` on x86 (the two-row setting is currently guarded by `__ARM_FEATURE_MATMUL_INT8`).

Source: [pinned ggml-cpu.c](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c#L320-L329).

### 2. The matrix path packs the RHS once per matmul, not once per output row

In `ggml_compute_forward_mul_mat`, when `src1` is not already `vec_dot_type`, GGML converts each RHS row into the dot type in the operation's work buffer. The conversion is partitioned across worker threads along K blocks. A barrier follows before the dot-product phase.

The inner `ggml_compute_forward_mul_mat_one_chunk` then walks output rows and passes the same `src1_col` to each row's dot product. Thus the current code already avoids re-quantizing the RHS separately for every output row inside one matmul.

Sources:
- [RHS conversion and barrier](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c#L1419-L1473)
- [row loop and dot dispatch](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c#L1233-L1285)

This is important: do not propose a duplicate conversion that upstream already removed.

### 3. A likely remaining reuse opportunity is inside the dot kernel

On x86, Q4_K advertises `nrows=1`. For a given activation vector, each output-row dot therefore processes the same Q8_K activation blocks again while reading a different Q4_K weight row. The scheduler has a multi-row contract (`num_rows_per_vec_dot`, temporary interleaved results, then `ggml_deinterleave_f32`), but the x86 Q4_K kernel currently asserts `nrc == 1`.

There is already a useful upstream precedent: the ARM Q4_K implementation accepts `nrc=2` under its SVE + MATMUL_INT8 path and interleaves two weight rows. This proves the scheduler/dot ABI is used for real multi-row Q4_K work on another architecture, but it does not mean the ARM implementation can be copied to AVX2. See [pinned ARM implementation](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/arch/arm/quants.c#L2567-L2676).

This makes a two-row Q4_K × Q8_K kernel the first concrete redundancy experiment: load/decode an activation block once, apply it to two independent weight rows, and accumulate two outputs. Start with two rows, not four; expand only if register pressure and measured decode throughput justify it.

The change must update the dot implementation and the CPU trait together. Merely changing `nrows` is invalid because the x86 dot function currently asserts one row and the scheduler's output layout must be respected.

Sources:
- [Q4_K trait](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c#L320-L329)
- [x86 Q4_K dot kernel](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/arch/x86/quants.c#L2167-L2345)
- [multi-row scheduler contract](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c#L1196-L1285)

## Ranked hypotheses

| ID | Potential waste | Proposed experiment | Main risk | Priority |
|---|---|---|---|---|
| R1 | Re-reading/re-decoding the same Q8_K activation blocks for adjacent Q4_K output rows in the stock single-row dot path | Implement Q4_K × Q8_K `nrc=2` on x86 and enable two-row scheduling for this type only; scope it to decode/small batches because tiled matmul already handles larger batches | Register pressure, changed accumulation order, poor decode shape occupancy | 3 |
| R2 | Qwen3-Next linear-attention block feeds the same `cur` tensor to three independent projections (`wqkv`, `wqkv_gate`, `ssm_beta_alpha`); each `mul_mat` can independently pack that same activation to Q8_K | Add a diagnostic conversion trace keyed by source tensor identity + target dot type + shape; then prototype graph-lifetime reuse if duplicate bytes/time are material | Cache lifetime, graph concurrency, differing target dot types, aliasing | **1** |
| R3 | Qwen3-Next repeats Q/K heads into a larger V-head count before GDN, materializing two expanded tensors | Add explicit interleaved Q/K broadcast mode to GDN and bypass both `REPEAT` ops on CPU; audit every backend before making the graph change global | Tiled vs interleaved head mapping, backend compatibility, contiguous-row assumptions | 2 |
| R2 | The same hidden-state row may be converted to Q8_K independently by separate matmul nodes (e.g. sibling projections or expert paths) | Trace graph node inputs and count repeated (source tensor, target quant type, shape) conversions; only then prototype graph-lifetime packed-RHS reuse | Lifetime, aliasing, thread synchronization, extra memory, graph reuse semantics | 2 |
| R3 | Same activation data may be packed to the same dot type for separate operators with different weight types | Extend R2 trace across Q4_K/Q5_K/Q6_K consumers; cache only when the exact source tensor and quantized representation match | Cache key correctness and memory lifetime | 3 |
| R4 | Temporary work-buffer setup and repeated per-op dispatch/barriers may dominate small decode matmuls | Profile graph node timings and count barriers/bytes before changing scheduler | Instrumentation overhead; changes can shift scheduling | 4 |
| R5 | Tiled/MoE paths may already fuse or reuse work that the generic matmul path repeats | Audit actual Qwen3.5 graph dispatch and tiled eligibility before touching expert kernels | Incorrect assumptions about which path runs | 5 |

## Required investigation sequence

1. Finish the current isolated compiler-flag validation (LTO and loop-unroll). Do not combine it with a kernel patch.
2. Add a diagnostic-only trace for the target graph: matmul node, weight type, RHS tensor identity, RHS shape, selected dot type, selected `nrows`, and whether the tiled path handles the node.
3. Count exact duplicate RHS conversions by source tensor identity and dot type. If the count is zero or negligible for the measured workload, reject R2/R3 before implementation.
4. Prototype R1 as a separate patch against pristine upstream. Keep the one-row x86 path as fallback.
5. Add deterministic arithmetic tests for 1-row vs 2-row outputs across aligned and tail shapes, plus full-model output parity.
6. Run five interleaved 50-prompt pairs. Compare decode, prefill, TTFT, wall time, RSS, failures and truncation. Repeat a winner on an independent runner.
7. Only combine individually winning patches, then repeat the full-model gate.

## Measurement rules

- Full-model decode is the primary target; report prefill separately.
- No microbenchmark can promote a candidate. It may diagnose why a full-model result changed.
- No patch is accepted if it changes generated output, causes failures, adds material RSS, or produces a confidence interval that overlaps 1.00×.
- Preserve the exact model SHA, upstream commit, compiler, flags, CPU fingerprint, thread count, holdout order, context and sampling settings.
- A 1–5% improvement is worth keeping only if it repeats and survives the complete workload.

## Current conclusion

The source audit has found one concrete, testable reuse opportunity (R1), not proof that llama.cpp is full of waste. Upstream already quantizes the RHS once per matmul and reuses it across output rows at the scheduler level. The next question is whether x86 Q4_K can share the *loaded/decoded activation block* across two adjacent weight rows without paying more in registers or scheduling overhead.


## Additional source-audit finding: repeated RHS packing in Qwen3-Next linear-attention blocks

The pinned model graph builder contains a stronger graph-level candidate than the original R1 kernel idea.

In `src/models/qwen3next.cpp`:

1. `build_layer_attn_linear(cur, il)` calls `build_qkvz(cur, il)`.
2. In the optimized `wqkv` path, `build_qkvz` constructs:
   - `build_lora_mm(layer.wqkv, input)`;
   - `build_lora_mm(layer.wqkv_gate, input)`.
3. Back in `build_layer_attn_linear`, it also constructs:
   - `build_lora_mm(layer.ssm_beta_alpha, cur)`.

The same `cur` tensor is passed as the RHS to all three independent projection nodes. These are separate `MUL_MAT` operations, not one fused operation. The generic CPU `MUL_MAT` path packs a non-dot-type RHS into the selected `vec_dot_type` inside each operation's work buffer. Therefore, when these three weight tensors select the same dot input type (Q3_K/Q4_K/Q5_K/Q6_K all use Q8_K in the CPU traits at this pin), the same activation row is a candidate for three independent Q8_K packings per linear-attention layer.

This is a **source-level duplicate-work candidate**, not yet a runtime-confirmed count for the exact downloaded GGUF. The exact weight types and graph-node execution need a diagnostic trace. The cache must key on source tensor identity, source layout/shape/strides, target dot type, and graph execution lifetime; pointer equality alone is insufficient if storage is reused or views differ.

Pinned sources:
- [Qwen3-Next projection builder](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/src/models/qwen3next.cpp#L304-L329)
- [Qwen3-Next linear-attention block](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/src/models/qwen3next.cpp#L385-L420)
- [CPU RHS packing inside MUL_MAT](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c#L1419-L1473)
- [Q4_K/Q5_K/Q6_K CPU dot-type traits](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c#L315-L370)

### R1 scope correction: tiled matmul already addresses the large-batch case

The same pinned source has an x86 tiled K-quant matmul path. It accepts Q4_K and Q8_K/F32 inputs, builds activation tiles, and reuses the packed/reordered activation tile across multiple weight rows in its microkernel. However, the tiled path is only selected when the RHS row count is at least 8 (unless explicitly forced for testing). For decode with one token/row, it falls back to the stock dot-product path.

Consequently:
- R1 is a decode/small-batch hypothesis, not a general claim that all x86 Q4_K matmuls reread activations inefficiently.
- Prefill at batch sizes >= 8 may already use the tiled path; a new two-row dot kernel may not run there.
- R2 is now the top audit priority because it targets redundant activation packing across separate graph nodes, which the per-op tiled kernel cannot automatically share.

Pinned sources:
- [tiled Q4_K support and activation unpack](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/tiled/tiled.cpp#L29800-L29900)
- [tiled minimum batch gate](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/tiled/tiled.cpp#L56400-L57400)

## Revised investigation sequence

1. Finish the current isolated compiler-flag validation.
2. Confirm the exact model architecture and the presence/types of `wqkv`, `wqkv_gate`, and `ssm_beta_alpha` in the benchmark GGUF.
3. Add a diagnostic-only trace for repeated RHS packing, keyed by source tensor identity, shape/strides and dot type; count bytes and time per graph execution.
4. If the three Qwen3-Next projections really pack the same source to Q8_K independently, prototype graph-lifetime packed-RHS reuse. Preserve the existing per-op fallback.
5. Keep R1 as a separate decode-only experiment; do not combine it with R2.
6. Run arithmetic correctness and exact output parity, then the five interleaved full-model 50-prompt pairs.
7. Only retain a candidate with repeatable end-to-end speed gain and no material memory regression.


## Additional candidate: remove Q/K head-repeat materialization before Gated Delta Net

The Qwen3-Next builder has an explicit conditional expansion when `num_k_heads != num_v_heads`:

- reshape Q and K to insert a singleton head dimension;
- call `ggml_repeat_4d` on both tensors by `repeat_factor = num_v_heads / num_k_heads`;
- reshape each expanded result back to the full value-head count.

At the pinned revision, `ggml_repeat_4d` creates a new tensor with `GGML_OP_REPEAT`, and the CPU implementation writes repeated values into that output. This is not a view-only reshape: it materializes two expanded activation tensors every linear-attention layer where the head counts differ.

The GDN API header itself contains a TODO for explicit Q/K broadcast configuration and documents `H_v % H_k == 0`. The CPU GDN kernel already indexes source Q/K heads with modulo (`iv1 % neq1`, `iv1 % nek1`), which implements **tiled** broadcasting. But the model builder's repeat/reshape sequence produces an **interleaved** repetition pattern. Removing the repeats and relying on modulo would therefore silently change head-to-vector mapping and is not correct.

A viable experiment is to add an explicit GDN broadcast mode (tiled vs interleaved), preserve the builder's current interleaved semantics, and have the CPU kernel select source head `iv1 / repeat_factor` for the interleaved case. Then the graph can pass the smaller Q/K tensors directly and avoid two repeat materializations. This needs parity tests against the current expanded tensors and backend-by-backend audit before a global graph change.

Pinned sources:
- [Qwen3-Next Q/K repeat sequence](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/src/models/qwen3next.cpp#L505-L535)
- [GDN API's broadcast TODO and shape contract](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/include/ggml.h#L2466-L2490)
- [CPU GDN tiled-head indexing](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ops.cpp#L11378-L11395)
- [REPEAT creates an output tensor](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml.c#L2599-L2620)
- [CPU REPEAT implementation](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ops.cpp#L1728-L1835)

This is lower priority than R2: the tensors may be small in decode, but it is a direct pair of avoidable copies and a clear CPU-specific kernel opportunity.


## Quick probe results (local synthetic, 2026-12-10)

Added `benchmarks/quick_repeat_broadcast_probe.cpp`. It reproduces the exact interleaved head mapping from the Qwen3-Next graph builder, compares the existing materialize-then-consume path with direct broadcast indexing, and rejects any nonzero output mismatch.

Environment: x86_64 AMD EPYC 9V74 virtualized runner, 3 visible CPUs, GCC 14.2.0, `-O3 -march=native -ffast-math`. This is a local microbenchmark, not the project's GitHub Actions runner and not a llama.cpp end-to-end result.

Three repetitions produced these approximate ranges:

| Tokens T | Repeat R | Avoided output writes (Q+K) | Materialize + consume | Direct broadcast consume | Ratio |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 8 KiB | 0.222–0.233 us | 0.127–0.138 us | 1.63–1.82x |
| 1 | 4 | 16 KiB | 0.442–0.445 us | 0.253–0.267 us | 1.67–1.76x |
| 8 | 2 | 64 KiB | 1.91–1.97 us | 1.02–1.06 us | 1.81–1.93x |
| 8 | 4 | 128 KiB | 3.58–3.75 us | 2.07–2.19 us | 1.63–1.81x |
| 32 | 2 | 256 KiB | 7.84–8.65 us | 4.05–4.66 us | 1.68–2.13x |
| 32 | 4 | 512 KiB | 15.40–16.50 us | 8.20–8.91 us | 1.73–2.01x |
| 128 | 2 | 1 MiB | 35.82–37.08 us | 16.11–16.53 us | 2.21–2.30x |
| 128 | 4 | 2 MiB | 63.85–66.05 us | 34.02–40.84 us | 1.56–1.90x |

All 8 shape combinations had exact parity (`parity_abs=0`). The ratio includes both repeat-copy loops and a simple consumer; it is **not** a prediction of whole-model speedup. It proves only that the copies are removable and that direct indexing is competitive in this synthetic access pattern. The production GDN kernel must be patched and tested against its current output before any performance conclusion.

### Quick-test disposition

- **R3 / QK repeat elimination:** advance to a CPU-only prototype. This is the only candidate with an executable parity + timing probe so far. Keep the existing interleaved semantics: source head = `value_head / repeat_factor`, not modulo.
- **R2 / duplicate Q8_K packing:** source-level duplicate candidate confirmed; no runtime counter or pack-time measurement yet. Next fast test should instrument RHS conversion bytes/time by source tensor identity + dot type.
- **R1 / Q4_K two-row dot:** source-level reuse opportunity confirmed; no AVX2 kernel prototype or arithmetic test yet. Do not rank it ahead of R3 until a prototype exists.

## R3 implementation constraint: explicit CPU GDN broadcast mode

A deeper check of the pinned implementation confirms that the repeat removal cannot be done by deleting the graph nodes alone:

- `src/models/qwen3next.cpp` explicitly reshapes Q/K as `[head_dim, 1, num_k_heads, tokens]`, repeats the singleton dimension, then reshapes to `[head_dim, num_v_heads, tokens, seqs]`. The resulting head mapping is interleaved: destination head `h` reads source head `floor(h / repeat_factor)`.
- `ggml/src/ggml-cpu/ops.cpp`, in `ggml_compute_forward_gated_delta_net_one_chunk`, currently computes `iq1 = iv1 % neq1` and `ik1 = iv1 % nek1`. That is not the interleaved mapping for an unexpanded Q/K tensor.
- `ggml/src/ggml.c` validates GDN types and state dimensions but does not require Q/K head counts to equal V's head count. The CPU kernel does, however, currently assume its input Q/K heads are already expanded when it uses modulo indexing.

Therefore the safe prototype must:
1. Add an explicit opt-in GDN op parameter for interleaved Q/K broadcast, set only by the Qwen3-Next graph.
2. In the CPU GDN kernel, when that flag is set, validate `H % q_heads == 0` and `H % k_heads == 0`, then map `iq1 = iv1 / (H / q_heads)` and `ik1 = iv1 / (H / k_heads)`.
3. Leave the existing modulo path unchanged for every other architecture and for the default op.
4. Remove the two Q/K `ggml_repeat_4d` materializations only in that Qwen3-Next graph path.
5. Test exact GDN output and recurrent-state parity for single-token decode, multi-token prefill, multiple sequences, and non-unit repeat factors before the full-model run.

The earlier copy/consumer probe validates the interleaved indexing arithmetic and zero parity for its synthetic consumer. It does **not** validate the stateful GDN recurrence or prove that the current CPU kernel can safely accept unexpanded Q/K. No production patch or full-model result is claimed yet.

## CPU-only prototype staged: interleaved GDN broadcast (2026-12-10)

An isolated patch and a manual full-model workflow are now staged on the experiment branch.

Patch: `patches/qwen3next-interleaved-gdn-bcast.patch`

- Adds an opt-in GDN op flag (op-param slot 3); the default tiled mapping remains unchanged.
- In the CPU GDN kernel, opt-in mode maps each V head to its interleaved Q/K source head using `head / (H_v / H_k)`.
- Removes the two Q/K `REPEAT` materializations from the Qwen3-Next graph and enables the flag on the underlying GDN result.
- The patch is applied only to the candidate tree in the CPU-only validation workflow. It is not safe to use as a general multi-backend change until CUDA/Metal/Vulkan/SYCL implementations are audited and taught the same mapping.

Workflow: `.github/workflows/qwen35-gdn-bcast-single.yml`

- Manual `workflow_dispatch` only; no automatic triggers.
- Builds pristine pinned upstream and the patched candidate separately.
- Runs one complete 50-prompt baseline and one complete 50-prompt candidate against the same immutable Qwen3.5-4B Q4_K_M model.
- Records decode/prefill throughput, TTFT, wall time, RSS, completion/truncation counts, and exact response parity.
- This is a first end-to-end screening run, not statistical acceptance. A positive result must be repeated in paired runs before any merge.

**Status at commit time:** patch and workflow files are committed, but no build or GitHub Actions run has yet validated this patch. The workflow is ready for manual dispatch; do not describe the candidate as compiled, parity-tested, or faster until its artifact says so.
