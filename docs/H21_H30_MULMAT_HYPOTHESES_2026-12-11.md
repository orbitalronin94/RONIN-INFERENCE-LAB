# H21–H30: ten new MUL_MAT reduction hypotheses

**Date:** 2026-12-11  
**Target:** `ggml-org/llama.cpp@756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Model gate:** Qwen3.5-4B Q4_K_M, pinned GGUF SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`  
**Baseline conditions:** Release, `-O3 -DNDEBUG -fomit-frame-pointer`, 4 decode threads / 1 batch thread, 50-prompt deterministic holdout, identical model and upstream commit.

## Why this batch

The full-model profiler placed roughly 90% of sampled worker-0 operation wall time in `MUL_MAT`. Those timings include synchronization waits, so they identify the critical path, not exclusive CPU cycles. H21–H30 therefore target the matrix-multiplication execution path and its input/output traffic. They are hypotheses, not claimed improvements.

This batch deliberately avoids repeating H11–H20 (multi-row GEMV, sibling Q8_K activation reuse, RMSNorm fusion, scale metadata unpack, Gated DeltaNet fusion, type-conversion removal, generic scheduler tuning, zero-fill removal, workspace lifetime reuse, and affinity).

## Ten hypotheses

### H21 — Decode-only GEMV dispatch
For one-token decode shapes, bypass generic matrix-multiplication setup and dispatch directly to a specialized Q4_K × Q8_K row kernel. Measure setup, task creation and barrier savings separately from kernel time. Keep prefill on upstream's existing path.

### H22 — Prefill-only multi-column kernel
For prompt batches with multiple activation columns, test a dedicated tile shape that reuses each Q4_K weight block across several columns before eviction. Do not apply it to single-token decode. Compare multiple prompt lengths to avoid tuning to one shape.

### H23 — Eliminate Q8_K activation layout conversion
Trace whether the active Q4_K path quantizes into one Q8_K layout and then repacks/copies it for the selected dot kernel. If confirmed, make the producer emit the consumer layout directly. This is a layout/traffic hypothesis, not H12's sharing of one conversion between sibling projections.

### H24 — Fused Q8_K quantize-and-consume tile
Prototype a bounded tile pipeline that quantizes a small activation tile to Q8_K and consumes it immediately in the matrix kernel, avoiding a full intermediate activation buffer. Test scratch lifetime, repeated use, and cache pressure; only worthwhile if the same activation is not needed by later consumers.

### H25 — Q4_K weight-row packing for decode locality
Prepare a compact, cache-line-aligned row representation for the decode kernel so the 144-byte Q4_K blocks and scale metadata are consumed with fewer split loads. Include packing cost and resident-memory overhead in full-model results; preserve canonical GGUF storage and fallback.

### H26 — Integer-domain accumulation across K blocks
Delay conversion of per-block integer dot products to float and combine compatible scale factors before the final reduction. Prove accumulator bounds for the full Q4_K range, handle d/dmin separately, and compare logits/output parity. Reject if overflow or numerical drift changes generated tokens.

### H27 — Q8_K block-sum production specialized for Q4_K
Inspect whether the active quantizer computes/stores Q8_K `bsums` that the chosen Q4_K kernel immediately reloads. Test a producer-consumer contract that keeps the needed sums in registers or a compact adjacent layout. Measure end-to-end quantization plus dot cost, not the dot alone.

### H28 — Remove per-row temporary dot-result traffic
Trace the `tmp` buffer in the active `mul_mat` chunk path. For the single-row decode case, test direct accumulation into the final output when the scheduler's ownership guarantees no write race. Retain the current temporary/deinterleave contract for all unsupported shapes.

### H29 — Fuse parallel FFN gate/up projections
For Qwen3.5 parallel FFN blocks, the gate and up projections consume the same activation. Test concatenating their Q4_K rows into one logical projection, executing one matmul, then splitting the output. This can remove duplicate dispatch/activation preparation without changing the mathematical projections. Account for packed-weight preparation, extra memory, output ordering, and graph scheduling.

### H30 — Shape-aware matmul work partition
Instead of one global task partition, choose the work unit from actual matrix shape: output rows, K blocks, and activation columns. The objective is fewer tiny tasks and less barrier imbalance on decode while retaining enough parallelism for prefill. This is distinct from generic thread-affinity or scheduler tuning: the policy is tied to measured `MUL_MAT` dimensions.

## Test order and acceptance

1. **First diagnostic pass:** H21, H23, H27 and H28. These target decode overhead and avoid large persistent packed-weight sidecars.
2. **Second pass:** H22, H24 and H30 for prefill/tile shape and task balance.
3. **Higher-risk structural pass:** H25, H26 and H29, only after the simpler candidates establish a baseline.

Do not run ten uncontrolled full-model jobs simultaneously. Use one pinned runner at a time (or a serialized matrix), interleave baseline/candidate order, and run the complete 50-prompt holdout. For any candidate that survives an initial diagnostic:
- at least five paired A/B repeats on the same runner class;
- exact output parity and 50/50 successful prompts for both builds;
- report decode tok/s, prefill tok/s, TTFT, p50/p90 wall time, peak RSS, cold-start/preparation cost, and runner topology;
- retain raw responses, logs, build flags, source diff and model/upstream hashes;
- reject any result that wins only on a microbenchmark, loses a material metric, or is not repeatable.

**No candidate is promoted to the maintained runtime or merged on the basis of this document.**
