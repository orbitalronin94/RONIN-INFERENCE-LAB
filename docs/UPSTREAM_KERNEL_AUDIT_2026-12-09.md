# Upstream kernel audit — Q4_K CPU path

**Pinned source:** `ggml-org/llama.cpp@756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**pudit date:** 2026-12-09

## Confirmed execution path

1. CPU type registration is in [`ggml/src/ggml-cpu/ggml-cpu.c`](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c). The `GGML_TYPE_Q4_K` trait binds:
   - `vec_dot = ggml_vec_dot_q4_K_q8_K`;
   - `vec_dot_type = GGML_TYPE_Q8_K`;
   - `nrows = 1` on x86 (the value becomes 2 only under pRM `__ARM_FEATURE_MATMUL_INT8`).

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

## Current measured candidate — prepared-scale V7 AVX2

The three-runner kernel tournament and its independent repeat show that the V7 full-row AVX2 kernel with pre-unpacked Q4_K scales is consistently faster than the pinned upstream x86 kernel on this synthetic 4096×4096 projection:
- First tournament: 1.062×–1.078×, median 1.074×.
- Independent repeat: 1.051×–1.083×, median 1.054×.
- All six runner executions passed checksum parity.
- Preparation cost: approximately 3.1–5.4 ms. Memory correction: the full prepared sidecar is 9,699,328 bytes in addition to the 9,437,184-byte mapped tensor; +262,144 was only the difference between representation sizes, not incremental memory. A scale-only 16-byte/block sidecar is estimated at 1,048,576 bytes and must be benchmarked.

This is sufficient to justify a carefully isolated full-model experiment, **not** to merge the kernel. The V7 benchmark uses a prepared sidecar layout; the upstream dot ABI receives row pointers and does not itself provide tensor ownership/lifetime. A cache cannot be added casually. Any integration must prove bounded memory, safe invalidation on model unload, correct behavior with mmap and non-AVX2 fallback, and a net Qwen3.5 speed increase after cold-start/preparation costs.

## Rejected candidate — AVX-512 VNNI

The current Ronin VNNI row kernel measured about 2.5× slower than upstream x86 on both VNNI-capable runners. Do not dispatch it or spend integration effort on this implementation. The workflow failure in run 48411674000 was a build-target error, not a performance result; the kernel's rejection is based on the separate completed kernel tournament.

## Speed-only integration gate

No runtime patch enters the maintained llama.cpp fork unless paired complete-model A/B demonstrates a repeatable net speed increase. Preserve the upstream AVX2 and generic paths as controls/fallbacks. Reject any candidate that only wins a synthetic kernel test, loses after preparation/memory costs, is inconclusive, or materially regresses prefill/decode, latency or RSS.

Before any candidate integration, require:
- exact Q4_K/Q8_K block and full-row output checks against upstream generic;
- ASan/UBSan and non-AVX2 fallback tests;
- real Qwen3.5 Q4_K weight tensors with identical deterministic synthetic Q8_K activations for upstream and V7, plus repeated A/B timings (workflow: `.github/workflows/benchmark-q4k-real-tensor.yml`);
- bounded cache lifecycle/release tests, safe model-unload invalidation and explicit memory cap;
- full-model prefill/decode, TTFT, p50/p95, load/cold-start and peak-RSS comparison.

If any gate loses, delete the candidate rather than retaining a slower runtime path.


## Real Qwen3.5 weight harness initialization correction

The first real-GGUF harness runs (including [48415965972](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48415965972) and [48419644209](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48419644209)) appeared to show a V7 parity failure on `blk.20.ffn_down.weight`. The diagnostic established that the harness had omitted `ggml_cpu_init()`. Upstream Q4_K kernels use CPU FP16 lookup tables initialized there; without it, upstream returned zero while V7/scalar returned 2.74774. Those runs are invalid and do not establish a V7 correctness failure.

The harness now calls `ggml_cpu_init()` and compares upstream x86, upstream generic, independent scalar and V7 outputs. Corrected diagnostic [run 48420237579](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420237579) passed parity on three real Qwen3.5 Q4_K tensors. The three-runner V7 repeat [48420739479](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420739479) showed full-copy V7 was CPU-dependent and used 13,639,680 bytes of sidecar per 13,271,040-byte tensor. V8 scale-only passed 10,000-block reference parity on three runners and then beat upstream on all nine real-weight comparisons in [run 48422329821](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48422329821): median 1.074×, range 1.042×–1.121×, max absolute error ~2e-6. Its sidecar is 1,474,560 bytes per tensor (11.11% of source), preparation 0.81–1.11 ms. Activations remain deterministic synthetic Q8_K. V8 is the preferred integration candidate; next prove full-model speed and RSS improvement.

## Source and license notes

The pinned upstream source is MIT-licensed. Any copied or modified upstream file must retain the ggml authors' copyright and MIT license notice. Keep a file-level map from every patch hunk to this exact upstream commit.

## Three-runner hypothesis tournament update (2026-12-09)

The manual A/B matrix [run 48412012881](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48412012881) completed successfully on three GitHub-hosted AMD runners. It compared 4096×4096 synthetic Q4_K × Q8_K projections with 31 repetitions and interleaved candidate/upstream order. All candidates returned the same aggregate checksum.

- Prepared-scale full-row V7 AVX2: **1.062×–1.078×** versus pinned upstream x86 in the interleaved measurements; median **1.074×**.
- Preparation: 3.98–5.26 ms; full prepared sidecar: 9,699,328 bytes, while the original mapped tensor is 9,437,184 bytes. The earlier +262,144-byte delta was not incremental memory. Approximate break-even for the tested projection: 119–161 repeated invocations (median about 140).
- V5 scale-shuffle is CPU-dependent: 1.078× on EPYC 7763, but 0.927×–0.936× on EPYC 9V74. It is not a portable default.
- The current VNNI row kernel is approximately 2.5× slower than upstream x86 on both VNNI-capable runners. Reject this implementation.

This elevates V7 to the first integration candidate, but it remains a synthetic projection result. It does not validate GGUF tensor lifetime, preparation cost across all model projections, model graph scheduling, logits or full-model tokens/s. Keep upstream as the default until the complete Qwen3.5 A/B passes.

Full raw results and runner metadata: [UPSTREAM_Q4K_HYPOTHESIS_TOURNAMENT_2026-12-09.md](UPSTREAM_Q4K_HYPOTHESIS_TOURNAMENT_2026-12-09.md).

## Third synthetic repeat and random-block correctness check

[Run 48417847204](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48417847204) added an independent 10,000-random-block reference test and passed it on all three runners. The synthetic projection A/B again favored V7: EPYC 7763 1.073×, EPYC 7763 1.069× and EPYC 9V74 1.095× (median 1.073×). All checksums matched. This confirms only the synthetic workload. It does not override the real-GGUF parity blocker above.

The corrected real-weight run [48420237579](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420237579) allocates a 13,639,680-byte full sidecar per tested tensor, in addition to the 13,271,040-byte mapped source. The earlier +368,640-byte difference was not the actual incremental allocation. A 16-byte/block scale-only sidecar is estimated at 1,474,560 bytes per tensor and is the next optimization to benchmark.
