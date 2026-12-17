# Ronin Engine v1 — native CPU runtime

This branch starts the long-term Ronin-owned inference engine as an isolated Rust implementation. It does **not** replace the pinned llama.cpp control or claim end-to-end performance yet.

## Design contract

- Target first: x86-64 CPU, Qwen3.5-4B Q4_K_M.
- llama.cpp remains the external correctness/performance oracle until Ronin can load, tokenize, prefill and decode the same model independently.
- Keep proven work: bounded GGUF parsing, read-only mmap tensor views, direct-from-mmap preparation, Q4_K full-row GEMV, fused full-K accumulation and the multi-row 16/64-row experiments.
- Revalidate each optimization in the Rust engine. A C++ microbenchmark win is a candidate, not an automatic Rust speedup.
- Keep scalar reference, AVX2/FMA and any future ISA paths separate; runtime dispatch must never execute unsupported instructions.
- Every fast path has a scalar/reference fallback and differential tests.
- Measure cold preparation, steady-state decode, prefill, TTFT, wall time and peak RSS. No kernel-only result is described as model throughput.
- No minimum percentage threshold: any positive, repeatable net model-level gain can qualify if correctness holds and regressions are disclosed.

## What is and is not carried forward

**Candidates to port and remeasure**
1. Read-only mmap + zero-copy GGUF tensor views.
2. Direct mmap-to-prepared-row layout (avoid materialize-then-pack).
3. Full-row Q4_K × Q8_K GEMV with accumulators retained across the complete K dimension.
4. Multi-row/shared-activation paths for 16 and 64 rows, selected only for shapes where they win.
5. Runtime CPU-feature dispatch and the independent GGML arithmetic oracle.

**Not promoted**
- Prepared-metadata sidecar patch: current upstream integration diverged from reference outputs and regressed full-model prefill/decode.
- AVX-512 VNNI Q4_K candidate: slower than upstream in measured comparisons.
- T05 frame-pointer flag and H28 direct-store change: not repeatable net full-model wins.
- Prefetch and other hypotheses remain experiments until measured.

## Implementation milestones

### E0 — Rust core and format contracts
Create a dependency-light crate, establish exact GGUF quantized block layouts, compile/test in CI. No unsafe SIMD yet.

### E1 — GGUF reader and mmap
Port bounded metadata/tensor parsing and zero-copy read-only views. Validate file bounds, alignment, dimensions, tensor byte sizes and model SHA.

### E2 — scalar quantized kernels
Port the Q4_K × Q8_K scalar oracle independently. Differential-test randomized blocks and edge cases against the canonical GGML reference.

### E3 — prepared full-row GEMV
Implement direct mmap preparation and scalar full-row execution. Measure preparation break-even, extra memory and real Qwen3.5 tensors.

### E4 — AVX2/FMA and multi-row kernels
Add SIMD only after scalar parity. Test 1/4/16/64 rows and multiple working sets. Select by measured shape/CPU dispatch, retaining fallback.

### E5 — first executable model slice
Load GGUF, embed/tokenize using verified tokenizer metadata, execute one complete projection/normalization path, then progressively add Qwen3.5 blocks. Compare intermediate tensors/logits with llama.cpp.

### E6 — full Qwen3.5-4B inference
Implement prefill, recurrent state, GQA/KV cache, output head, greedy decode and a minimal CLI. Run the fixed 50-prompt holdout.

### E7 — optimization tournament
Accumulate only individually validated compatible improvements, then benchmark the combined engine against pinned llama.cpp on identical hosts and inputs.

## First acceptance gate

cargo test --manifest-path engine/ronin-core/Cargo.toml must pass. Subsequent gates add format differential tests, sanitizers where applicable, exact model/tokenizer pins, 50 prompts, repeated A/B measurements and explicit memory accounting.
