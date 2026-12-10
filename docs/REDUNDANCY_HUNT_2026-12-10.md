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
| R1 | Re-reading/re-decoding the same Q8_K activation blocks for adjacent Q4_K output rows | Implement Q4_K × Q8_K `nrc=2` on x86 and enable two-row scheduling for this type only | Register pressure, changed accumulation order, poor decode shape occupancy | **1** |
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
