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
   - It fuses Q4_K scale/min unpack with the block dot and handles Q8_K block sums for the affine minimum term.
   - Lower-ISA and generic fallbacks are retained in the same upstream source.

3. The matrix scheduler is also in [`ggml/src/ggml-cpu/ggml-cpu.c`](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c), in `ggml_compute_forward_mul_mat_one_chunk`. It passes `bs`, `bx`, `by` and `nrc` according to `type_traits_cpu[type].nrows`, then deinterleaves temporary dot outputs. The two-row path is an explicit matrix-kernel contract, not simply four independent GEMVs with the same activation.

## Consequences for Ronin

- The old four-row prototype cannot be substituted by changing the Q4_K function pointer. Upstream's x86 scheduler advertises one row, and its temporary/deinterleave contract is not a four-row ABI.
- Do not set x86 Q4_K `nrows=2` or `4` without implementing and testing both the dot ABI and the scheduler's output layout for prompt and decode shapes.
- The old Ronin block-dot implementation was measured 2.25–2.89× slower than upstream GGML x86 on a same-host synthetic projection. It is rejected as a replacement.
- The Ronin AVX-512 VNNI row kernel is also rejected: direct upstream comparisons measured about 2.5×–3.3× slower across three CPU runners. ISA availability did not make this implementation faster.
- The only promising kernel candidate is prepared-scale full-row V7 AVX2. Two independent three-runner synthetic projection tournaments measured 1.062×–1.102× (median 1.078×) and 1.051×–1.083× (median 1.054×), with matching checksums. A separate real Qwen3.5 Q4_K tensor test measured about 1.046×–1.080× with synthetic Q8_K activations. None of these is a full-model result.

## Current integration hypothesis — metadata-only V7 sidecar

The original V7 prepared representation contains fp16 `d`/`dmin`, 16 unpacked scale/min bytes and the 128-byte Q4 payload: 148 bytes per block versus 144 canonical bytes. The earlier +2.78% figure compares the size of one representation with the canonical block size. If a separate prepared buffer coexists with the original mmap-backed GGUF tensor, the actual extra resident payload is close to a second copy of the tensor.

The next experiment stores only **16 scale/min bytes per block** (11.1% of canonical Q4_K payload size) and reads `d`, `dmin` and `qs` directly from the original tensor. This metadata-only layout is a new hypothesis; it has not yet been benchmarked and may perform differently from the full prepared-block copy.

The prepared metadata patch is designed to:
- keep canonical GGUF bytes and upstream Q4_K quantization unchanged;
- prepare sidecars only for contiguous, 2D, host-resident Q4_K tensors in CPU-only mode, with AVX2/FMA/F16C support;
- allocate sidecar tensors in an additional GGML context and CPU buffer owned by `llama_model::impl::ctxs_bufs`, so their lifetime follows model lifetime;
- use the existing Q4_K scheduler operation with the unchanged `nrows=1`, `nrc=1` contract;
- call the prepared AVX2/FMA/F16C dot only when a valid sidecar is attached;
- retain the original upstream AVX2 dot and generic fallback for every unsupported shape, build, backend or CPU.

The prototype uses the CPU tensor `extra` pointer to reference the sidecar and is deliberately restricted to CPU-only model loading. Mixed CPU/GPU use is not supported by this experiment.

## Rejected VNNI full-model attempt

The VNNI kernel is already rejected by direct kernel measurements. A separate full-model diagnostic [run 48411674000](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48411674000) did not produce throughput data: the pristine build completed `llama-bench` but the workflow requested a non-existent `llama-cli` target and stopped before the patched build or A/B. This is a workflow target error, not a model-performance result. The new prepared-metadata workflow builds `llama-server` and uses a persistent-server holdout instead.

## Patch and acceptance gate

- Patch generator: [`scripts/patch_upstream_prepared_q4k.py`](../scripts/patch_upstream_prepared_q4k.py)
- Paired persistent-server A/B: [`.github/workflows/benchmark-upstream-prepared-q4k.yml`](../.github/workflows/benchmark-upstream-prepared-q4k.yml)
- Result summarizer: [`scripts/summarize_upstream_prepared_q4k.py`](../scripts/summarize_upstream_prepared_q4k.py)
- Detailed sidecar design: [`UPSTREAM_Q4K_PREPARED_META_SIDECAR_2026-12-09.md`](UPSTREAM_Q4K_PREPARED_META_SIDECAR_2026-12-09.md)
- Kernel tournament data: [`UPSTREAM_Q4K_HYPOTHESIS_TOURNAMENT_2026-12-09.md`](UPSTREAM_Q4K_HYPOTHESIS_TOURNAMENT_2026-12-09.md)

The short gate requires at least 1.02× median decode speedup, prefill at least 0.98×, exact generated-output parity, p90 TTFT no worse than 1.10×, server startup overhead no more than 2 seconds and peak RSS increase no more than 512 MiB. The loader log must prove that the metadata sidecar was actually activated.

Passing the short gate is not merge approval. The candidate still needs the complete 50-prompt holdout and at least three independent runner executions. If full-model throughput does not improve after preparation, memory and cold-start costs, remove the patch and retain only the research result.

## Source and license notes

The pinned upstream source is MIT-licensed. Any copied or modified upstream file must retain the ggml authors' copyright and MIT license notice. Keep a file-level map from every patch hunk to this exact upstream commit.
