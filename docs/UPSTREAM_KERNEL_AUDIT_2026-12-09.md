# Upstream kernel audit — Q4_K CPU path

**Pinned source:** `ggml-org/llama.cpp@756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Audit date:** 2026-12-09

## Confirmed execution path

1. CPU type registration is in [`ggml/src/ggml-cpu/ggml-cpu.c`](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c). The `GGML_TYPE_Q4_K` trait binds:
   - `vec_dot = ggml_vec_dot_q4_K_q8_K`;
   - `vec_dot_type = GGML_TYPE_Q8_K`;
   - `nrows = 1` on x86 (the value becomes 2 only under ARM `__ARM_FEATURE_MATMUL_INT8`).

2. The x86 implementation is [`ggml/src/ggml-cpu/arch/x86/quants.c`](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/arch/x86/quants.c), function `ggml_vec_dot_q4_K_q8_K`.
   - It asserts `n % QK_K == 0` and `nrc == 1`.
   - Its AVX2 branch already uses `_mm256_maddubs_epi16`, `_mm256_madd_epi16` and FMA accumulation.
   - It fuses the Q4_K scale/min unpack with the block dot and handles Q8_K block sums for the affine minimum term.
   - Lower-ISA and generic fallbacks are retained in the same upstream source.

3. The matrix scheduler is also in [`ggml/src/ggml-cpu/ggml-cpu.c`](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c), in `ggml_compute_forward_mul_mat_one_chunk`. It passes `bs`, `bx`, `by` and `nrc` according to `type_traits_cpu[type].nrows`, then deinterleaves the temporary dot outputs. The two-row path is an explicit matrix-kernel contract, not simply four independent GEMVs with the same activation.

## Consequences for Ronin

- The old four-row prototype cannot be substituted by changing the Q4_K function pointer. Upstream's x86 scheduler advertises one row, and its temporary/deinterleave contract is not a four-row ABI.
- Do not set x86 Q4_K `nrows=2` or `4` without implementing and testing both the dot ABI and the scheduler's output layout for prompt and decode shapes.
- The old Ronin block-dot implementation was measured 2.25–2.89× slower than upstream GGML x86 on a same-host synthetic projection. It is rejected as a replacement.
- The more promising candidate is the Ronin prepared-scale full-row path: one real Qwen3.5 Q4_K tensor showed a 1.046–1.138× range versus upstream x86 on earlier three-runner tests, with a retained prepared copy and cold preparation cost. This remains a single-tensor result with synthetic Q8_K activations, not a model throughput win.
- Its integration problem is now explicit: prepared weights need a lifetime-safe per-tensor cache/sidecar. Do not silently reinterpret canonical GGUF storage or make every Q4_K consumer read a private layout.

## Current minimal candidate — runtime-dispatched VNNI

The new experiment script `scripts/patch_upstream_q4k_vnni.py` adds a function-level AVX-512 VNNI implementation immediately beside the existing x86 Q4_K dot operation. It:
- keeps the upstream `ggml_vec_dot_q4_K_q8_K` signature and the `nrc=1` contract;
- does not change `type_traits_cpu.nrows`, the scheduler, row layout or quantization format;
- caches CPU feature detection rather than checking ISA on every output row;
- retains the upstream AVX2 implementation and generic fallback as the default on unsupported CPUs;
- preserves the Q4_K affine minimum correction and per-block scale semantics.

The implementation is a candidate only. It has not yet been compiled or benchmarked against the pinned full-model upstream build. The manual workflow `.github/workflows/benchmark-upstream-q4k-vnni.yml` is the acceptance experiment; no speedup is claimed before its artifacts exist.

## First safe patch hypothesis

Add an **opt-in prepared-Q4_K CPU path** behind upstream's existing GGML Q4_K dot operation boundary. Keep canonical GGUF bytes and upstream's current AVX2 implementation as the default/fallback. Add a bounded, per-tensor prepared-scale cache only for the target projection set, then measure cache build cost, bytes, cold start and repeated decode use. No global repack by default.

Before model integration, the patch must pass:
- exact Q4_K/Q8_K block and full-row output checks against upstream generic;
- ASan/UBSan and non-AVX2 fallback tests;
- the actual Qwen3.5 target tensor with identical activation bytes and repeated A/B timings;
- cache lifecycle/release tests and an explicit upper memory bound.

The 50-prompt full-model A/B remains the final acceptance gate. If the cache cost or full-model result loses, delete the candidate.

## Source and license notes

The pinned upstream source is MIT-licensed. Any copied or modified upstream file must retain the ggml authors' copyright and MIT license notice. Keep a file-level map from every patch hunk to this exact upstream commit.
