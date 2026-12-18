# H05 Q4_K code review — findings before the next optimization

Reviewed branch: `feat/ronin-native-engine-v1`
Reviewed baseline commit: `1d87f87f005dd803a424c3670b876a425cb83a487fb3e7da4fa0b2bd77927a9a`
Scope: `engine/ronin-core/src/q4k.rs`, with emphasis on the H05 GEMV path and SIMD dispatch.

This is a static code review. No source changes to the kernel and no new performance claim are made here.

## Findings

### P1 — AVX-512 VNNI kernel is unreachable through runtime dispatch

`q4k_row_dot_avx512vnni` is compiled with `avx512f,avx512vl,avx512vnni,fma,f16c`, and both the main GEMV path and row-dot FFI select it only when `q4k_simd_kind() == 2`. However, `q4k_simd_kind()` currently returns only `1` (AVX2) or `0`; it never detects or returns `2`. Consequently the AVX-512 implementation cannot be selected by these dispatch sites.

**Action:** implement ordered feature detection for the complete target-feature set (including AVX-512F, AVX-512VL, AVX-512VNNI, FMA and F16C), return 2 only when every required feature is present, and add dispatch tests. Keep AVX2 as the fallback. Benchmark on a runner that actually exposes AVX-512; do not infer benefit from a different CPU.

### P1 — H05 creates scoped OS threads inside each GEMV call

In `q4k_gemv_into`, the parallel branch uses `std::thread::scope` and `scope.spawn` for every invocation once the row threshold is met. H05 reduces this to at most two workers, but it does not reuse worker threads across projections. Model inference invokes many projections, so repeated thread creation/join can consume a meaningful fraction of decode latency.

**Action:** profile thread creation/join separately from kernel time. Then compare a persistent executor (or the engine's existing shared worker pool, if one exists) against H05 under identical full-model A/B conditions. Do not introduce a second independent pool if the engine already owns one.

### P2 — Two parallel GEMV implementations duplicate scheduling and quantization

The file contains the main `q4k_gemv_into` path and a separate `ronin_q4k_gemv_parallel_ffi` path. Both quantize activations and distribute output rows, but they have different policies: the main path obeys H05 worker/row thresholds and runtime SIMD dispatch; the FFI path always starts up to the requested number of scoped workers and wraps activations in `Arc`.

**Action:** identify all callers and designate one canonical implementation. Share validated shape handling, activation quantization and row scheduling rather than allowing benchmark and production entry points to drift.

### P2 — Per-call activation allocation and quantization remain on the projection path

Every `q4k_gemv_into` call allocates a fresh `Vec<BlockQ8K>` and quantizes the complete input vector before dispatch. This is correct for arbitrary inputs, but sibling projections that consume the exact same normalized activation may repeat the work.

**Action:** profile quantization as a fraction of total MUL_MAT time first. If material, add an explicit immutable quantized-activation view with a lifetime/generation contract; never cache by pointer alone or reuse across normalization/residual changes. Validate byte-for-byte Q8_K parity against the pinned GGML quantizer.

### P2 — H05 benchmark result is not sufficient to validate the scheduler's production behavior

The H05 tuning is read once through `OnceLock`, and the default worker count is clamped to 1..4. The effective count is also capped by `available_parallelism()` and output rows. Environment overrides set after the first call have no effect. This is reasonable for a process-level setting, but the benchmark must record the effective worker count and threshold, not merely the environment variables.

**Action:** emit effective configuration once at engine startup or into benchmark metadata; add tests for invalid/zero/oversized environment values and the one-time initialization behavior.

### P2 — Parallel FFI worker errors are silently discarded

In `ronin_q4k_gemv_parallel_ffi`, a worker's failed `read_q4k_block` returns from that worker closure only; the outer function still returns 0. Current length validation makes that branch unlikely for a well-formed tensor, but the FFI contract should not report success if a worker fails.

**Action:** make the worker path infallible after validation (decode directly from validated slices), or collect and propagate worker errors. Add malformed-input and failure-path tests.

## Recommended implementation order

1. Fix and test SIMD dispatch, especially AVX-512 reachability (correctness/feature safety first).
2. Instrument the actual model run: time Q8_K quantization, row kernel, thread launch/join, and projection dimensions; record the share of total decode and prefill.
3. Unify the two GEMV entry points and use the engine's existing worker pool if available.
4. Only then implement activation reuse or register-blocked multi-row GEMV, selected by measured profile.
5. For each change, run the same pinned Qwen3.5-4B full-model paired A/B against llama.cpp with identical CPU affinity/thread budget, alternating order and greedy token parity. Keep prefill and autoregressive KV-cache decode separate. Promote only after fresh confirmation pairs.

## Explicit non-findings

- This review does not establish that any one finding explains the ~32% gap.
- The AVX-512 code's existence is not evidence that it ran in the H05 tournament.
- No performance change should be merged on the basis of static inspection alone.


## Model-path findings that affect the benchmark interpretation

### P1 — Current Qwen3.5 graph is explicitly first-token-only

`qwen35_model::forward_first_token` rejects any state whose position is not zero. The full-attention path also rejects nonzero positions and documents that RoPE/KV reads for later tokens are not implemented. This means the current native model path cannot yet produce a real autoregressive sequence with evolving KV cache. A first-token full-graph forward is useful for numerical/kernel diagnosis, but it is not a complete generation benchmark.

**Action:** keep the first-token path as a diagnostic gate. The decisive end-to-end gate must add later-token RoPE, full-attention KV-cache reads/writes, recurrent-state advancement, stop/token handling, and paired autoregressive generation against llama.cpp before claiming full-model decode performance.

### P1 — Projection hot path allocates a new output vector for every projection

Both full-attention and recurrent layer paths call a local `project` wrapper that returns a newly allocated `Vec<f32>`; the Q4_K GEMV implementation itself allocates its output vector and a fresh Q8_K activation vector. The surrounding layer also allocates normalized vectors, split Q/G vectors, Q/K buffers, FFN intermediates and residual outputs.

**Action:** after correctness is locked, introduce reusable per-sequence/per-layer scratch buffers and an `*_into` projection API so output and activation storage can be reused. Avoid unsafe aliasing; prove buffer lifetime and non-overlap. Measure allocation count/bytes and wall-time contribution before and after.

### P2 — Scalar transformer operators may dominate outside MUL_MAT

`ops.rs` explicitly describes its RMSNorm, residual, SwiGLU and related operators as scalar correctness baselines. The model executes these operators repeatedly around each projection. Even a faster Q4_K kernel may not translate linearly into full-model speed if vector operations, repeated tensor lookup, conversion and allocation dominate.

**Action:** profile the whole graph by operator family. Optimize only the measured top contributors, preserving the pinned GGML accumulation order where token parity depends on it.


## Follow-up implementation status (2026-12-18)

### Implemented in the feature branch

- Runtime dispatch now selects AVX-512 VNNI only when AVX-512F, AVX-512VL, AVX-512VNNI, FMA and F16C are all detected. AVX2/FMA/F16C remains the fallback.
- Added a host-feature dispatch test that verifies the selected path never claims unsupported features.
- The legacy parallel GEMV FFI now delegates to the canonical validated GEMV implementation. This removes duplicate activation quantization, duplicate row scheduling and the old worker-error-swallowing implementation.

### Still open; do not describe as fixed

- The canonical GEMV still uses scoped OS threads per parallel call. A persistent pool requires a lifetime-safe executor integration and must not introduce a second pool alongside an engine-level scheduler. This remains a measured optimization task.
- Activation Q8_K buffers and projection outputs are still allocated per call. Reuse requires explicit scratch-buffer ownership and activation-generation identity; pointer-only caching is unsafe.
- Qwen3.5 execution still supports first-token forward only. Later-token RoPE/KV-cache and complete autoregressive generation remain unimplemented in this path.
- Scalar RMSNorm/SwiGLU/residual operators and repeated tensor lookup/allocation have not yet been optimized.

### Validation in progress

- Rust core CI and the existing full-model-vs-llama workflow were triggered by the implementation commit.
- A dedicated five-pair workflow compares the previous H05 commit, the fixed implementation and llama.cpp on the same runner, same CPU affinity, pinned Qwen3.5-4B model and shared first-token ID.
- No speedup is claimed until these jobs finish and their artifacts are inspected.
