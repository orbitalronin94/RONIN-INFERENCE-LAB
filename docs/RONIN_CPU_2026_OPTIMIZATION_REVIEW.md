# RoninCPU — 2026 CPU inference optimization review

**Date:** 2026-12-09  
**Scope:** CPU-only decode and quantized GEMV; GitHub-hosted x86 runners.  
**Status:** literature review plus measured kernel experiments; not an end-to-end performance claim.

## Executive decision

Prioritize data reuse, independent accumulators, multi-row GEMV and cache/streaming behavior before adding more ISA-specific arithmetic. A wider vector instruction is not automatically a faster model: decode is frequently limited by weight movement, and the winning kernel depends on the matrix shape, cache residency, row count and thread count.

## Relevant 2026 work

1. **FairyFuse — Multiplication-Free LLM Inference on CPUs via Fused Ternary Kernels** (April 2026).  
   The paper exploits ternary weights and fuses several sub-GEMVs into AVX-512 masked add/subtract work. It reports 32.4 tok/s on a Xeon 8558P and a 1.24x end-to-end result against llama.cpp Q4_K_M for its specialized model.  
   Source: https://arxiv.org/abs/2604.20913  
   **Applicability:** useful direction for a future ternary model/format experiment, not a drop-in optimization for existing Q4_K GGUF weights.

2. **ExaGEMM — Exploration Framework for CPU-Driven ML Inference via Associative In-Register Computing for Low-Bit GEMM** (July 2026).  
   It explores low-bit kernels around register-resident lookup tables and workload-aware hardware support.  
   Source: https://arxiv.org/abs/2607.14622  
   **Applicability:** motivates studying register pressure, data reuse and shape-specific dispatch. The paper's hardware co-design assumptions must not be confused with gains on stock GitHub CPUs.

3. **On-device large language models: a survey of model compression and system optimization** (May 2026).  
   It organizes optimization around compression, kernel fusion, runtime/compiler work and KV-cache management, with an Accuracy/Latency/Energy/Memory evaluation protocol.  
   Source: https://doi.org/10.1007/s10462-026-11538-1  
   **Applicability:** adopt separate accuracy, latency and memory gates; never rank kernels on speed alone.

4. **I/O for LLM inference: a survey of storage and memory bottlenecks** (July 2026).  
   It separates weight, KV-cache and activation traffic and uses roofline reasoning to identify the active bottleneck.  
   Source: https://doi.org/10.1007/s10462-026-11651-1  
   **Applicability:** profile the actual decode path and working set; use cache-resident microbenchmarks only as diagnostic evidence.

5. **Q4_K AVX-512 VNNI GEMV experiment** (public reproducibility report, 2026).  
   It reports a 1.35–1.47x isolated kernel improvement but no end-to-end gain at its tuned eight-core point (0.951x); it also shows a small-core case where the candidate helped.  
   Source: https://github.com/0xkaushik-ai/q4k-avx512-vnni  
   **Applicability:** directly supports our rule to compare kernel and whole-model performance at multiple thread counts.

6. **llama.cpp CPU Q4_K multi-row / expert-dot discussion** (December 2026).  
   The described approach decodes a quantized block once for multiple output rows and prefetches future weight rows; reported gains are workload-specific and the discussion distinguishes exactness testing from speed.  
   Source: https://github.com/ggml-org/llama.cpp/discussions/34057  
   **Applicability:** high-priority candidate for our next GEMV design: amortize scale/min unpack and reuse activation/weight data across rows.

## RoninCPU experiments

### Existing Q4_K baseline

The current prototype is a cache-resident Q4_K × Q8_K block dot product. It has scalar, AVX2 and runtime-dispatched AVX-512 VNNI implementations. It is not yet a full GGUF operator. The independent canonical arithmetic gate described below now passes 10,000 randomized valid block pairs against the pinned upstream GGML implementation.

### Dual-accumulator AVX2 experiment

Commit `fdf083e6ca267012fce5732b40fcad07671adefcdb81204e1322fac5dbeb01f1` added a second AVX2 implementation with two independent vector accumulators.

GitHub Actions run 48299004985, hosted x86-64 CPU without AVX-512:
- Scalar: 206.444 ns/block (4.844 M blocks/s)
- AVX2 original: 25.4259 ns/block (39.330 M blocks/s)
- AVX2 dual accumulator: 24.6213 ns/block (40.615 M blocks/s)
- Identical aggregate checksum; per-case parity passed.

This is approximately 3.3% over the original AVX2 path on this single runner/run. It is a hot-cache kernel result, not a model-level speedup. It requires repeat measurements before promotion.

### Four-accumulator and shared-activation multi-row experiments

Commit `f665f38564475e70d0070801eb3f8560a1421fdd4f58ea9c40274b9fe60c57cb`, run 48299086661, AMD EPYC 9V74 (4 vCPU, AVX-512 VNNI available):
- AVX2 original: 21.0424 ns/block.
- AVX2 dual accumulator: 20.7497 ns/block (+1.4%).
- AVX2 four accumulators: 21.0727 ns/block (-0.14% vs original).
- AVX-512 VNNI: 20.7273 ns/block (+1.5% vs original).
- All aggregate checksums matched; per-case parity passed.

Four accumulators did not help. VNNI's gain over AVX2 was also too small to justify a promotion.

### Four-row shared-activation GEMV experiment

Commit `a3a70c22d17215ee547bd68a96465629dd0661eefa3bf8a6622fd9ee48636901`, run 48299193277, AMD EPYC 7763 (4 vCPU, AVX2; AVX-512 unavailable):
- Four separate AVX2 row calls: 25.3527 ns/output block.
- Batched four-row kernel, reusing each loaded Q8 activation slice: **23.3422 ns/output block**.
- Improvement: approximately **7.9%** per output block in this hot-cache test.
- Checksums match; four output rows pass scalar parity.

This tests data reuse rather than merely widening SIMD. The subsequent three-replica working-set matrix below gives broader evidence, but the primitive remains experimental pending sanitizers and a same-host llama.cpp comparison.

## Next experiments, ordered by expected leverage

1. Integrate the validated GGUF `TensorView` pack adapter into an explicit model-load experiment; preserve the original read-only mapping and keep the packed copy disposable.
2. Add a versioned transformed-weight cache keyed by source model hash, tensor identity, dimensions, Q4_K type and pack-layout version. Measure cache hit/miss, pack time, cold load, warm load and peak RSS.
3. Exercise the adapter against real Q4_K matrices from the pinned Qwen3.5-4B GGUF, not only synthetic fixtures. Compare row-major and block-major projections with identical activations and output checksums.
4. Collect exact-zero Q8_K activation-block frequency from real layers during prefill and decode. Keep exact skipping opt-in until observed sparsity and end-to-end benefit are established.
5. Implement CPU/shape-aware selection between AVX2 shared-four-row and VNNI shared-four-row kernels; include thread-count and matrix-shape sweeps. Current measurements show AVX2 can beat VNNI materially on Intel runners.
6. Integrate the chosen operator into the minimal GGUF execution path and compare logits/token parity, TTFT and decode against pinned llama.cpp on the same host/model/threads.
7. Keep prefetch disabled by default; revisit only with cache-miss evidence and repeatable wins across CPU families.

## Promotion gates

- Correctness: canonical GGML reference parity and sanitizers.
- Kernel speed: at least three independent runner executions; report median and p90; candidate must exceed measurement noise (target >= 3% repeatable).
- Model speed: no promotion without end-to-end prefill/decode, TTFT and peak RSS on identical conditions.
- Regression: retain scalar fallback and runtime CPU feature dispatch; never execute AVX2/VNNI on unsupported hardware.
- Quality: no quantization/model-format change without a fixed quality holdout.

## Explicit non-goals

- Do not claim FairyFuse's ternary results transfer to Q4_K.
- Do not equate VNNI availability with a guaranteed win.
- Do not publish hot-cache blocks/s as tokens/s.
- Do not replace canonical upstream kernels until correctness and end-to-end performance gates pass.


### Independent GGML reference gate and second-host four-row result (2026-12-09)

The repository now includes `runtime/ronin_cpu/q4_k_ggml_reference_test.cpp`, an independent arithmetic oracle adapted from the generic `ggml_vec_dot_q4_K_q8_K_generic` in the exact pinned llama.cpp revision used by the tournament: `756aea708a097e27c1aa437c4f1a2059c592ab8a` (source file blob `77850abd8bf2af8dc82f1b20abac492e08d5dd6b`). It deliberately decodes packed scales/minima and Q4 nibbles independently of RoninCPU's helper, then compares scalar, AVX2 and VNNI results on 10,000 deterministic randomized valid Q4_K/Q8_K block pairs.

GitHub Actions run 48299588931 passed the new gate: **10,000 randomized blocks matched the pinned GGML reference**. The full validation workflow also passed Python/unit tests, both kernel builds, holdouts, YAML matrices, versioned contracts and hardware capture.

On the same run's Intel Xeon 6975P-C runner (4 logical CPUs), three-repeat hot-cache A/B measurements were:
- Four separate AVX2 row calls: 18.7138 ns/output block (p90 18.8749).
- Four-row shared-activation AVX2: **16.3757 ns/output block** (p90 16.5737), a **12.5% lower median latency** in this run.
- Both paths produced the same checksum. This repeats the direction of the earlier AMD EPYC 7763 result, but remains a small hot-cache benchmark; it is not evidence of a 12.5% end-to-end tokens/s gain.

The four-row primitive remains experimental after the broader matrix: 16/64-row grouping was consistently positive in the latest three replicas, but four-row behavior still regressed on the Intel host at 8 MiB and 512 MiB. Add sanitizers and a same-host llama.cpp comparison before considering promotion. No kernel is promoted based on these results alone.


### Multi-row working-set matrix across three runners (2026-12-09)

The new benchmark `runtime/ronin_cpu/q4_k_multiblock_gemv_bench.cpp` measures 4/16/64 output rows at 16 KiB, 256 KiB, 8 MiB, 64 MiB and 512 MiB working sets. Small sets are looped until at least 65,536 output blocks have been measured; each case uses one warmup and three timed repetitions, reporting the median. Run **48304689059** completed on three independent 4-vCPU runners: two AMD EPYC 9V74 hosts (32 MiB L3) and one Intel Xeon 6973P-C host (480 MiB L3). Scalar, individual AVX2 and shared-activation paths passed parity with matching checksums in every case.

Speedup is individual-call latency divided by shared-kernel latency; values above 1 are faster:

| Working set | 4 rows | 16 rows | 64 rows |
|---|---:|---:|---:|
| 16 KiB (L1-sized) | 1.036–1.074× | 1.066–1.087× | 1.049–1.062× |
| 256 KiB (L2-sized) | 1.016–1.065× | 1.024–1.073× | 1.036–1.069× |
| 8 MiB | 0.976–1.064× | 1.026–1.127× | 1.008–1.128× |
| 64 MiB | 1.055–1.111× | 1.075–1.142× | 1.040–1.072× |
| 512 MiB | 0.973–1.055× | 1.067–1.228× | 1.053–1.150× |

The 16- and 64-row workloads were faster in all three replicas for all five working sets. The four-row case had small regressions on the Intel Xeon 6973P-C at 8 MiB and 512 MiB. The largest observed gains were with 16/64 rows at 512 MiB. These are kernel microbenchmarks, not model tokens/s.

Cache classification depends on the CPU: 64 MiB fits inside the 480 MiB L3 of the Intel Xeon 6973P-C but exceeds the 32 MiB L3 of the AMD hosts; 512 MiB exceeds all observed L3 sizes. An earlier single-host Xeon 8573C run (260 MiB L3) showed regressions on a 64 MiB LLC-resident set. This discrepancy is why the kernel remains experimental: the results vary by CPU SKU and row count. The benchmark workflow is merged, but no universal speedup or production dispatch policy is claimed.


Implementation detail: the 16- and 64-row cases are not dedicated 16/64-row kernels; they repeatedly invoke the existing four-row shared-activation kernel over larger output-row groups. The measured gain therefore supports evaluating batched use of the 4-row primitive, not claiming a separate 16/64-row implementation.

### Prefetch and runner-portability matrix (2026-12-09)

Commit `39a3d05e75cf8b4c9e0cf132624d5908137e0a17cc7bb7d8acb21afd4bc56208` added a no-prefetch control and manual prefetch distances of 2, 8 and 32 Q4_K blocks. Run **48331793640** completed successfully on three 4-vCPU GitHub-hosted runners: two Intel Xeon Platinum 8573C hosts (260 MiB L3) and one AMD EPYC 7763 host (32 MiB L3). It covers 4/16/64 output rows and 16 KiB, 256 KiB, 8 MiB, 64 MiB and 512 MiB working sets. Each measured cell uses a warmup and three timed samples; the median is reported. Scalar, individual AVX2, shared-activation AVX2 and all three prefetch variants passed scalar parity with matching checksums.

**Decision: do not enable manual prefetch by default.** The EPYC 7763 replica showed no-prefetch shared-activation as the fastest of the shared variants in every 64 MiB and 512 MiB case; all three prefetch distances were slower there. The two Xeon 8573C replicas showed occasional small wins for a prefetch distance over the shared no-prefetch path, but the winning distance changed with row count and working set. At 512 MiB, the shared-activation path itself remained slower than individual row calls on all three replicas, even when prefetch reduced some of that regression. Thus prefetch did not establish a portable win over the best non-prefetch baseline.

The broader shared-activation result also changes with host: the EPYC 7763 replica regressed against individual AVX2 calls in all 15 row/working-set combinations (including a large 16-row 64 MiB regression); the Xeon 8573C replicas were mixed and more favorable in L1/L2 cases. This is a material portability warning, not a reason to discard the primitive: keep it experimental and select by measured shape/CPU only after repeated validation. The 3-replica run is evidence of CPU-SKU sensitivity, not a model-level result.

Raw per-replica CSVs are attached to Actions run [48331793640](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48331793640). The runner labels and CPU cache topology are captured alongside each CSV.

### Per-kernel CPU dispatch selector (2026-12-09)

Commit `a01afd0db242b8d2e5c0b41ef125463fb65180d139f768ca32f1be886ffe2d9f` adds a testable selector for the Q4_K × Q8_K block-dot prototype: AVX-512 VNNI when all required features are detected, otherwise AVX2, otherwise scalar. The selector is separate from CPUID detection so fallback ordering can be unit-tested without executing unsupported instructions. This is deliberately **per-kernel dispatch**, not a claim that the not-yet-built full runtime already dispatches every operator. The follow-up validation adds explicit selector tests, deterministic zero/subnormal/max-finite/scale-extreme fixtures, and an ASan/UBSan run. Promotion depends on that workflow passing.

The sanitizer-enabled validation completed successfully in Actions run **48332542218**: the independent 10,000-case oracle, selector-order tests and deterministic FP16/activation edge fixtures passed under both AddressSanitizer and UndefinedBehaviorSanitizer. This validates the current prototype and test coverage; it does not yet test a complete model execution graph.

### Full 4096×4096 projection, prepacked layout and L2 tile experiment (2026-12-09)

The new benchmark `runtime/ronin_cpu/q4_k_projection_bench.cpp` uses a synthetic 4096×4096 Q4_K projection (16 Q4_K blocks per output row; 9,437,184 bytes of weights). It compares GGUF-like row-major storage, block-major storage, and the four-row shared-activation kernel with row tiles of 64/128/256/512/1024/4096. The layout transform is reusable in `runtime/ronin_cpu/q4_k_layout.h`; the benchmark reports its one-time pack cost and temporary peak memory separately. Run **48333167838** passed scalar/AVX2/layout parity on all three runners, with identical output checksums.

| Runner CPU | Row-major AVX2 | Block-major + 4-row, best tile | Median reduction |
|---|---:|---:|---:|
| Intel Xeon 6975P-C | 19.096 ns | 16.586 ns (512 rows) | 13.1% |
| AMD EPYC 7763 | 25.865 ns | 23.050 ns (1024 rows) | 10.9% |
| AMD EPYC 9V74 | 20.748 ns | 18.175 ns (1024 rows) | 12.4% |

The block-major individual-row path was also faster than row-major by a small amount, while the shared-activation path added another ~9–12% over that layout on these runs. Tile sizes 256–1024 were close; there is no robust universal winner among them yet. The transform took 3.59–4.66 ms and temporarily held both 9 MiB layouts (about 18 MiB peak for this matrix). Based only on the measured per-call savings, the one-time pack cost would amortize after roughly 22–26 repeated GEMV calls for this same matrix versus row-major; this is a derived microbenchmark break-even, not a model-load or token-throughput claim.

A repeat on a second three-runner matrix, **48333483862**, passed the same parity gate and reproduced the improvement:
| Runner CPU | Row-major AVX2 | Block-major + shared 4-row, tile 512 | Median reduction |
|---|---:|---:|---:|
| Intel Xeon 6975P-C | 18.944 ns | 16.608 ns | 12.3% |
| Intel Xeon Platinum 8573C | 24.796 ns | 21.696 ns | 12.5% |
| AMD EPYC 9V74 | 20.653 ns | 18.176 ns | 12.0% |

The repeated matrix therefore covers four distinct CPU SKUs across the two runs (EPYC 7763, EPYC 9V74, Xeon 6975P-C and Xeon 8573C), with the shared layout faster in all six runner executions. Tile 512 was stable across the second matrix; the 8573C tile-1024 p90 was noisy, so no universal tile size is selected. The reusable pack/unpack helper also passed round-trip and invalid-shape tests under the normal validation suite and ASan/UBSan in run **48333454593**.

### AVX2 vs VNNI shared-four-row kernel and exact-zero skipping (2026-12-09)

Commit `0021abe6090c57f5d82e80fee75e9e21381c6548c12e949ff95ee1deebc5fddf` adds a four-row VNNI kernel that reuses each Q8_K activation slice across four output rows. The independent GGML oracle test was extended to validate all four outputs against the reference over 10,000 randomized blocks, only executing the function when CPUID confirms the complete VNNI feature set. Run **48335965401** passed.

Run **48335866917** measured AVX2 and VNNI four-row variants side by side:
- EPYC 7763: no VNNI available; AVX2 4-row, tile 256 = 24.420 ns/block.
- EPYC 9V74: AVX2 4-row, tile 256 = 19.071 ns; VNNI 4-row, tile 512 = 18.873 ns (~1.0% faster). VNNI tile 4096 regressed sharply to 33.558 ns.
- Xeon 6975P-C: AVX2 4-row, tile 512 = 17.201 ns; VNNI 4-row, tile 4096 = 19.411 ns and best VNNI tile 256 = 19.457 ns (~13.1% slower than AVX2 tile 512).

Checksums matched. **Do not select the widest ISA blindly.** Keep per-row VNNI dispatch available, but prefer the AVX2 shared-four-row path as the portable default until a CPU/shape-aware selector has repeated evidence; on VNNI-capable CPUs the best implementation can still be AVX2.

The same run measured exact-zero Q8_K block skipping, with parity checked against the scalar oracle. On EPYC 9V74, 25% zero blocks improved 19.086 → 14.317 ns/block (~25.0%), and 50% improved 19.039 → 9.578 ns (~49.7%). On Xeon 6975P-C, 25% improved 17.532 → 13.216 ns (~24.6%), and 50% improved 17.386 → 8.614 ns (~50.4%). EPYC 7763 showed a noisy 25% baseline (43.280 ns no-skip vs 23.900 ns skip), so that cell is not a clean cross-host estimate; at 50%, it improved 24.580 → 12.405 ns (~49.5%). At 0% sparsity, skipping provides no benefit and timings are noisy. Only exact all-zero Q8_K blocks are skipped; no near-zero threshold or real-model sparsity claim is made.

A follow-up benchmark revision raises each timing sample set from 5 to 11 repetitions and uses the median and nearest-rank p90. The three-runner repeat **48336115395** completed successfully, and the independent oracle + ASan/UBSan validation passed in **48336115664**.

The 11-sample repeat refines the comparison:
| CPU / replica | AVX2 shared 4-row, tile 256/512 | VNNI shared 4-row, tile 256/512 | 25% exact-zero skip | 50% exact-zero skip |
|---|---:|---:|---:|---:|
| Xeon 6975P-C (replica 1) | 17.523 ns (256) | 19.657 ns (256) | 17.380 → 13.164 ns (24.2%) | 17.561 → 8.702 ns (50.5%) |
| EPYC 9V45 | 13.175 ns (512) | 13.411 ns (512) | 13.001 → 9.708 ns (25.3%) | 13.121 → 6.600 ns (49.7%) |
| Xeon 6975P-C (replica 2) | 17.033 ns (256) | 19.374 ns (256) | 17.177 → 13.053 ns (24.0%) | 17.201 → 8.561 ns (50.2%) |

The repeat strengthens the decision: AVX2 four-row is ~12–14% faster than VNNI four-row on the two Xeon 6975P-C replicas; VNNI is ~1.8% slower than AVX2 on EPYC 9V45. The widest ISA is not the fastest kernel for this shape. Exact-zero skipping is stable in the repeat: ~24–25% at 25% sparsity and ~50% at 50%. All compared outputs retain matching checksums. The repeat did not include EPYC 7763, so that host's earlier noisy result remains a separate data point.

A second independent 11-sample repeat, **48336579164**, completed successfully on two Xeon 6975P-C replicas and one Xeon Platinum 8573C:
- AVX2 shared-four-row (best tile 256/512): 16.98–17.07 ns on 6975P-C and 22.01 ns on 8573C.
- VNNI shared-four-row: 19.18–19.53 ns on 6975P-C and 26.13 ns on 8573C. AVX2 therefore led by ~14–15% on 6975P-C and ~18.7% on 8573C.
- Exact-zero skip at 25%: 23.9–25.2% faster across all three replicas.
- Exact-zero skip at 50%: 49.5–51.5% faster across all three replicas.
All output checksums matched. This strengthens the portable AVX2 four-row default for these Intel runner SKUs; VNNI remains a valid per-row kernel, not the assumed fastest multi-row path.

This is the strongest evidence so far for testing a prepacked block-major layout: it improved the same 4096×4096 shape on four distinct CPU SKUs, unlike the inconsistent small-block prefetch experiment. It remains a single-thread synthetic projection benchmark. The next gates are to include the transformation in a model-load path, measure aggregate model load/RSS, exercise real GGUF tensor layouts and compare end-to-end decode against pinned llama.cpp. Do not silently rewrite the user's GGUF or claim the matrix result is a model speedup.

### GGUF mmap → TensorView → block-major pack path (2026-12-09)

The adapter `runtime/ronin_cpu/q4_k_gguf_layout.h` bridges the GGUF reader's `TensorView` to direct mapped-byte packing. It rejects non-Q4_K types, non-2-D tensors, K dimensions not divisible by 256, output rows not divisible by four, overflow and payload-size mismatches. It packs [K,N] tensor bytes into block-major storage without allocating an intermediate row-major vector and never modifies the source mapping. A synthetic real-GGUF mmap fixture exercises the complete reader → TensorView → pack path; Actions run **48337103078** passed the GGUF reader, independent oracle and ASan/UBSan gates. This is a loader building block, not yet automatic model loading.

A dedicated three-runner benchmark **48338156065** measured the 9 MiB synthetic GGUF path, including parse, mmap and packing, with 11 repetitions per packing variant. Direct mapped-payload packing was compared against materializing a 9 MiB row-major vector and then packing it:

| Runner CPU | Direct mmap pack median / p90 | Materialize + pack median / p90 | Median speedup | Peak RSS direct → baseline |
|---|---:|---:|---:|---:|
| AMD EPYC 7763 (replica 1) | 0.764 / 0.870 ms | 10.150 / 10.246 ms | 13.3× | 22,360 → 31,576 KiB |
| AMD EPYC 7763 (replica 2) | 0.690 / 0.785 ms | 10.069 / 10.211 ms | 14.6× | 22,312 → 31,528 KiB |
| Intel Xeon Platinum 8370C | 1.899 / 2.253 ms | 9.821 / 11.513 ms | 5.2× | 22,356 → 31,572 KiB |

The direct path avoids one extra 9,437,184-byte source-layout allocation and reduced measured peak RSS by about 9 MiB on every runner. GGUF parse took 0.026–0.037 ms and mmap open 0.010–0.011 ms. All direct and materialized outputs had the same full-payload checksum. Fixture writing is reported separately and is not included in pack timing. This is a synthetic loader-path measurement, not full-model load or decode performance.

A second experiment now uses the pinned **real Qwen3.5-4B Q4_K_M** artifact rather than a synthetic fixture. Model identity: `ggml-org/Qwen3.5-4B-GGUF`, revision `8d43d97`, file size **3,032,091,584 bytes**, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`. Actions run **48340901696** passed on three 4-vCPU GitHub runners (two EPYC 9V45 replicas and one EPYC 9V74); each variant used 11 samples, median and nearest-rank p90. It packed the largest eligible Q4_K tensor and the largest eligible projection tensor, preserving full-payload checksums.

| Real tensor | CPU replica | Direct mmap median / p90 | Materialize + pack median / p90 | Median speedup |
|---|---|---:|---:|---:|
| `token_embd.weight` · 357,580,800 B | EPYC 9V45 #1 | 128.854 / 135.751 ms | 273.560 / 316.205 ms | 2.12× |
| same | EPYC 9V45 #2 | 147.334 / 159.612 ms | 310.885 / 318.507 ms | 2.11× |
| same | EPYC 9V74 | 154.639 / 157.011 ms | 324.847 / 344.487 ms | 2.10× |
| `blk.0.ffn_down.weight` · 13,271,040 B | EPYC 9V45 #1 | 1.022 / 1.212 ms | 9.988 / 10.125 ms | 9.77× |
| same | EPYC 9V45 #2 | 1.300 / 1.348 ms | 11.724 / 11.949 ms | 9.02× |
| same | EPYC 9V74 | 1.397 / 1.625 ms | 11.153 / 11.501 ms | 7.98× |

The 358 MB embedding tensor saved approximately **341 MiB of peak RSS** (direct 726,316–726,480 KiB vs materialize+pack 1,075,392–1,075,644 KiB). The 13.3 MB projection tensor saved about **12.6 MiB**. The 9 MiB synthetic fixture in the same run showed 0.702–0.783 ms direct vs 8.050–8.491 ms materialize+pack (10.3–11.5×). All direct/materialized full-payload checksums matched. CSVs, model SHA, runner inventory and memory snapshots are retained in the three run artifacts.

This is now real-model tensor evidence for the loader optimization. It is still **not** a full model-load benchmark, a transformer operator benchmark or a token-generation speedup. The benchmark allocates the destination packed tensor and compares the extra row-major materialization path; automatic load integration, lifetime/cache policy, aggregate model RSS and end-to-end inference remain open.

A follow-up A/B tested a bounded-scratch transpose pack with tile sizes 16, 64 and 256 against the existing direct source-major mmap pack and materialize+pack baseline. Actions run **48342374123** passed on AMD EPYC 9V45, EPYC 7763 and EPYC 9V74 (three 4-vCPU replicas), with 11 samples and matching checksums for every tile.

| Tensor | Direct mmap median | Tile 16 | Tile 64 | Tile 256 | Materialize + pack |
|---|---:|---:|---:|---:|---:|
| 358 MB `token_embd.weight` | 124.4–174.8 ms | 160.1–234.0 ms | 156.5–229.9 ms | 153.2–235.4 ms | 259.5–383.1 ms |
| 13.3 MB `blk.0.ffn_down.weight` | 1.06–1.26 ms | 1.84–2.54 ms | 2.01–2.63 ms | 2.24–3.17 ms | 9.58–13.76 ms |

The scratch-transpose variants were consistently slower than direct source-major packing: about **23–35% slower** on the embedding tensor and roughly **74–195% slower** on the projection tensor. Scratch was bounded (up to 360 KiB for the embedding and 1.27 MiB for the projection), but the extra transpose/copy work did not pay off. **Keep the direct mmap source-major path as default; do not promote the tiled candidate.** The materialize+pack baseline remains much slower.

### GGUF reader hardening (R2)

The GGUF reader now rejects overlapping tensor payload ranges even when each tensor's range is individually in bounds, and reports unsupported GGML storage types explicitly rather than silently accepting a descriptor whose byte size cannot be validated. Regression fixtures cover overlapping payloads, unsupported types and dimension-to-byte-size overflow. The first overflow fixture exposed a test-order issue (the offset-bounds guard fired before the intended arithmetic guard); the fixture was corrected to keep one block in-bounds. The corrected full validation passed in Actions **48341113342**.

### Exact-zero Q8_K activation skipping and dispatch comparison (2026-12-09)

The 4096×4096 projection benchmark now tests an exact-zero skip at the K-block loop: if a Q8_K activation block has `d == 0.0f`, the complete Q4_K × Q8_K contribution is mathematically zero and the four-row weight tile can be skipped. No thresholding or approximate pruning is used. Zero blocks are interleaved through the 16 K blocks (25% or 50%) to avoid a trivially contiguous branch pattern.

Run **48334951699** passed scalar parity and completed on two AMD EPYC 7763 replicas and one AMD EPYC 9V74 replica. Across these runs, 25% exact-zero blocks reduced median time by approximately **24.6–26.1%**; 50% exact-zero blocks reduced it by approximately **49.6–50.3%**. The earlier contiguous-pattern experiment (run **48334567448**) independently showed approximately 23.5–25.1% and 43.5–51.4% reductions on EPYC 9V45, EPYC 9V74 and Xeon 6975P-C. With 0% zero blocks, the extra check was near-neutral in most samples, although one replica showed noisy overhead. Checksums matched the scalar reference for every sparsity level.

This is a promising **exact sparse fast path**, not proof that real model activations contain 25–50% zero Q8_K blocks. The next measurement must inspect actual activation distributions from representative model layers. Do not extend the rule to "nearly zero" blocks without an explicit approximation/quality budget.

### Runtime dispatch versus shared activation reuse

The projection benchmark also invokes the selected per-block kernel through the runtime selector and reports the chosen backend. On some hosted runners it selected AVX-512 VNNI; on EPYC 7763 and some EPYC 9V74 instances it selected AVX2. This confirms that the prototype's per-kernel selector follows the features actually exposed by the runner rather than assuming a fixed ISA.

On the VNNI-capable replicas in run **48334863711**, the selected VNNI per-row path was only modestly faster than the AVX2 per-row path (roughly 1–2%), while the AVX2 four-row shared-activation path was about 7–12% faster than selected VNNI per-row execution on the same projection. On the later AVX2-only replicas in run **48334951699**, the selected path fell back to AVX2 and the shared four-row path retained a smaller but positive advantage. The lesson is not "AVX2 beats VNNI"; it is that activation/weight reuse can outweigh a small per-block ISA advantage. A dedicated VNNI four-row kernel remains an open experiment.

### Existing fused Q4_K arithmetic and no-dequantization property

The current Q4_K × Q8_K block dot already avoids a temporary FP32/INT8 weight matrix. It extracts Q4 nibbles from the packed bytes in registers, applies per-group scales during integer accumulation, accumulates the minimum correction separately in an integer accumulator, and applies the global floating-point scales once when producing the final block result. Q8_K activations are consumed directly. This is the kernel-level fused scale/minimum path; a model-layer bias is not part of this block-dot interface and cannot honestly be claimed as fused until an output-projection operator exists.

### Same-host comparison against the optimized upstream GGML Q4_K kernel (2026-12-09)

The first direct upstream comparison exposed a large gap: on a 4096×4096 Q4_K × Q8_K projection, the original RoninCPU block-dot row path was about 2.2–2.9× slower than the pinned GGML AVX2 kernel. The upstream implementation keeps SIMD accumulators live across the full K row and reduces only once; RoninCPU initially reduced after every 256-value block.

The fused full-row AVX2 path plus a fast FP16 conversion closed most of that gap. The latest A/B (Actions **48359569709**) used **31 timed repetitions** per variant, identical quantized inputs, and pinned llama.cpp commit `756aea708a097e27c1aa437c4f1a2059c592ab8a`:

| Runner | GGML x86 | RoninCPU v3 FP16 table | v3 vs GGML | RoninCPU v5 scale-shuffle | v5 vs GGML |
|---|---:|---:|---:|---:|---:|
| AMD EPYC 9V74, replica A | 0.4155 ms | 0.4906 ms | 18.1% slower | **0.4494 ms** | 8.2% slower |
| AMD EPYC 9V74, replica B | 0.5175 ms | 0.6252 ms | 20.8% slower | **0.5501 ms** | 6.3% slower |
| Intel Xeon 6975P-C | 0.4838 ms | **0.4748 ms** | 1.9% faster* | 0.4999 ms | 3.3% slower |

`*` The 1.9% Intel margin is small and comes from one runner; it is not a general victory claim.

All candidates passed parity against GGML's generic Q4_K arithmetic oracle and produced matching checksums. The result is now clearly CPU-dependent: the scale-shuffle v5 path is about 8–12% faster than v3 on the two AMD replicas, while v3 is about 5% faster than v5 on Intel. A CPU-vendor-selected fused-row candidate (AMD → v5, otherwise v3) was then measured on three more runners (Actions **48360084796**, 31 repetitions): Intel Xeon 6975P-C selected v3 at 0.5032 ms versus GGML 0.5040 ms; AMD EPYC 9V74 selected v5 at 0.4517 ms versus 0.4140 ms; Intel Xeon Platinum 8370C selected v3 at 0.5505 ms versus 0.5419 ms. This keeps both Intel cases near parity while retaining the better AMD variant, but AMD remains about 9% behind. The vendor selector is still a prototype policy, not runtime dispatch for a complete model.

The tested full-row AVX-512 VNNI candidate was about 2.3–2.4× slower than GGML where available, and lost badly to the AVX2 full-row candidates. The separate VNNI block-dot A/B (Actions **48356466194**) showed the same direction. The experimental Q4_K selector now prefers AVX2 when present; VNNI remains a fallback experiment rather than a default chosen by ISA width.

A full-K four-row kernel that attempted to share Q8_K activation loads across four output rows was also tested (Actions **48358918053**). It was 18–33% slower than the best one-row fused path on the three runners, so it has been removed from the candidate code. Sharing activation loads is not sufficient if register pressure and per-row accumulation costs outweigh the saved loads.

These are synthetic projection/kernel measurements, not model-level or tokens/s results. The fused-row work remains an experimental branch/PR, not a production operator. The promotion gate remains: real GGUF layer tensors, output parity, repeatable same-host measurements, and ultimately full-model prefill/decode/TTFT against llama.cpp.

### Full-row kernel tournament: interleaved comparison and dispatch decision (2026-12-09)

GitHub Actions run [48360084796](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48360084796) completed successfully on three independent 4-vCPU runners. It compared the fused full-row AVX2 candidates with the pinned GGML x86 kernel from llama.cpp commit `756aea708a097e27c1aa437c4f1a2059c592ab8a`. Each runner used 31 timed repetitions; the interleaved A/B/C comparison rotated the execution order. Every implementation passed exact output parity against the independent generic GGML oracle (`max_abs=0`, `max_rel=0`) and produced checksum `-7200220.217`.

| Runner | GGML x86 | AVX2 FP16-table v3 | AVX2 F16C/scale-shuffle v5 | Better Ronin candidate |
|---|---:|---:|---:|---|
| AMD EPYC 9V74 | 6.3178 ns/block | 7.4871 | **6.9194** | v5 |
| Intel Xeon 6975P-C | 7.6908 ns/block | **7.5566** | 8.0008 | v3 |
| Intel Xeon Platinum 8370C | 8.2683 ns/block | **8.4417** | 8.9149 | v3 |

The v5 candidate is about 7.6% faster than v3 on this AMD runner; v3 is about 5.6% faster than v5 on both Intel runners. This supports retaining separate candidates for further testing, but **does not validate a vendor-only dispatch policy**. The separately timed vendor-selected path measured 6.8920, 7.6785 and 8.4003 ns/block respectively: still about 9.1% slower on EPYC, effectively tied on Xeon 6975P-C (within noise), and 1.6% slower on Xeon 8370C. No RoninCPU candidate has demonstrated a repeatable overall win over GGML x86.

The full-K two-row shared-Q8 implementation in the current PR head passed parity, but it was added after this run's tested source revision and therefore has **no performance result yet**. It must be included in a fresh three-runner comparison before any promotion. Keep the existing selector unchanged until that evidence exists.

This remains a synthetic projection microbenchmark (4096 rows × 4096 K, Q4_K × Q8_K), not a full model layer or end-to-end inference measurement. The measured result does not establish tokens/s or TTFT improvement.


### Follow-up interleaved tournament including the two-row candidate (2026-12-09)

Run [48361102704](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48361102704) completed successfully on three 4-vCPU AMD runners, with 31 repetitions, three warmup rounds and rotated interleaved order. All candidates, including the full-K two-row shared-Q8 implementation, passed exact parity against the pinned GGML generic oracle and returned the same checksum. The actual runner models from the artifacts were two AMD EPYC 9V74 replicas and one AMD EPYC 9V45 (not Intel):

| Runner | GGML x86 | Ronin v3 FP16 table | Ronin v5 F16C/scale-shuffle | Two-row shared-Q8 |
|---|---:|---:|---:|---:|
| AMD EPYC 9V74, replica A | 7.8693 ns/block | 9.4418 (+20.0%) | **8.3775 (+6.5%)** | 10.6405 (+35.2%) |
| AMD EPYC 9V45 | 4.9640 ns/block | 5.1517 (+3.8%) | **4.9667 (+0.05%)** | 5.2952 (+6.7%) |
| AMD EPYC 9V74, replica B | 6.3435 ns/block | 7.5420 (+18.9%) | **6.8242 (+7.6%)** | 8.4661 (+33.5%) |

Percentages are Ronin latency relative to GGML x86; positive means slower. This more controlled four-way tournament did **not** reproduce the apparent wins from the earlier three-way/one-warmup run. V5 is the strongest Ronin candidate on these AMD hosts, but it is still slower than GGML on all three. The two-row full-K/shared-Q8 candidate loses on all three runners (about 7–35% slower), so reject it as a performance direction and do not promote it.

The result supports keeping v5 as the leading AMD candidate for further profiling, but not claiming that RoninCPU beats GGML. The CPU-vendor selector still needs a similarly interleaved Intel validation before any vendor-specific dispatch policy can be considered. Next work should profile instruction mix, scale unpack, integer dot accumulation and register pressure on the strongest single-row path.

This remains a synthetic projection microbenchmark (4096 rows × 4096 K, Q4_K × Q8_K), not a full model layer or end-to-end inference measurement. No tokens/s or TTFT improvement is claimed.


### F16C conversion vs scale-shuffle ablation (2026-12-09)

Run [48362430068](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48362430068) compiled and passed on three AMD runners (two EPYC 9V45 replicas and one EPYC 7763), using 31 timed repetitions and three warmup rounds with a five-way rotated interleaved comparison. The new v6 candidate isolates hardware F16C conversion while broadcasting each unpacked Q4_K scale, instead of using v5's byte-shuffle scale replication. All five candidates passed exact output parity against the pinned GGML generic oracle and returned checksum `-7200220.217`.

| Runner | GGML x86 | v3 FP16 table | v5 F16C + scale shuffle | v6 F16C + scale broadcast |
|---|---:|---:|---:|---:|
| AMD EPYC 9V45 replica A | 4.9857 ns/block | 5.2928 (+6.2%) | **5.0867 (+2.0%)** | 5.3128 (+6.6%) |
| AMD EPYC 9V45 replica B | 4.5879 ns/block | 5.0457 (+10.0%) | **4.8793 (+6.4%)** | 5.2429 (+14.3%) |
| AMD EPYC 7763 | 8.5087 ns/block | 9.2621 (+8.9%) | **8.6058 (+1.1%)** | 9.4129 (+10.6%) |

Percentages are Ronin latency relative to GGML x86; positive means slower. v6 is 4.4–9.4% slower than v5 on all three runners. The scale-shuffle path is therefore worth retaining over the simpler broadcast ablation; **reject v6 as a performance candidate**. v5 remains the strongest Ronin candidate in this AMD sample, but it still trails GGML x86 by 1.1–6.4%. This run does not include Intel, so no Intel dispatch conclusion follows from it.

The five-way comparison also repeats the two-row shared-Q8 result as a negative control: it is 10.6–15.8 ns/block here, far behind both GGML and the single-row candidates. Do not select it.

This is still a synthetic Q4_K × Q8_K projection microbenchmark, not a real model layer or end-to-end inference. No tokens/s or TTFT gain is claimed.


### Cross-vendor repeat of the F16C scale ablation (2026-12-09)

Run [48362859724](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48362859724) repeated the five-way interleaved benchmark on a mixed CPU sample: AMD EPYC 9V45, Intel Xeon Platinum 8573C and AMD EPYC 9V74. The build, diagnostic disassembly capture, parity check and benchmark all passed on all three runners. Every candidate returned checksum `-7200220.217`.

| Runner | GGML x86 | v3 FP16 table | v5 F16C + shuffle | v6 F16C + broadcast |
|---|---:|---:|---:|---:|
| AMD EPYC 9V45 | 5.0031 ns/block | 5.3410 (+6.8%) | **5.1420 (+2.8%)** | 5.4715 (+9.4%) |
| Intel Xeon Platinum 8573C | 7.5593 ns/block | 8.2675 (+9.4%) | **7.7208 (+2.1%)** | 8.7370 (+15.6%) |
| AMD EPYC 9V74 | 6.5370 ns/block | 7.5407 (+15.4%) | **6.9802 (+6.8%)** | 7.8214 (+19.6%) |

Percentages are latency relative to GGML x86; positive means slower. This independent sample confirms the v6 broadcast ablation loses to v5 on all three CPUs (about 6.4–13.2% slower), including Intel. Reject v6. The v5 scale-shuffle path is still the best Ronin candidate in this sample, but remains 2.1–6.8% slower than GGML x86. v3 is also behind. The two-row shared-Q8 negative control remains substantially slower (13.1–13.2 ns/block).

This closes the current F16C-vs-shuffle question: retain v5 as an experimental candidate; do not promote v6 or claim a RoninCPU win. The benchmark remains synthetic and does not establish model-level throughput or tokens/s.


### Pre-unpacked Q4_K scale metadata: first cross-vendor win over GGML x86 (2026-12-09)

Commit `1becbf6f34358749c926e2d7f83239c22788e7a3fea5922a7ddca417afc36bcd` adds an experimental prepared-block representation. At model/weight preparation time, it expands the packed Q4_K scale/min metadata once per block; the hot row kernel then loads the prepared 16 bytes instead of re-running the packed 6-bit scale/min extraction. The Q4 payload remains unchanged. This adds 4 bytes per 144-byte source block (+2.78% weight storage); for the synthetic 4096×4096 matrix, 9,437,184 bytes becomes 9,699,328 bytes.

Actions run **48363720323** completed on three independent 4-vCPU GitHub runners, using 31 timed repetitions and an interleaved comparison against pinned llama.cpp commit `756aea708a097e27c1aa437c4f1a2059c592ab8a`. All candidates passed exact output parity against the generic GGML oracle and returned checksum `-7200220.217`.

| Runner CPU | GGML x86 median | Ronin v5 | Ronin v7 prepared | v7 latency improvement |
|---|---:|---:|---:|---:|
| AMD EPYC 7763 | 0.5319 ms | 0.5577 ms | **0.4729 ms** | **11.1%** |
| AMD EPYC 9V74 | 0.4124 ms | 0.4525 ms | **0.3838 ms** | **6.9%** |
| Intel Xeon 6975P-C | 0.4838 ms | 0.5055 ms | **0.4635 ms** | **4.2%** |

The prepared path is the first Ronin full-row candidate in this tournament to beat the pinned GGML x86 projection on all three tested CPU instances. The v5 path remains behind GGML on all three. v6 and the two-row path remain rejected. The result is promising, but it is a three-runner synthetic projection result, not a claim that RoninCPU is faster on all x86 CPUs or that full-model inference has improved.

Preparation took 3.81–4.77 ms per 4096×4096 matrix. Based on the measured per-call savings versus GGML x86, the one-time preparation cost amortizes after approximately **81–188 repeated projections** of that same matrix (host-dependent). This is only a derived microbenchmark break-even: a real runtime must include model-load time, transformed-weight cache hits/misses, aggregate memory overhead and the number of times each matrix is reused. Keep the prepared layout experimental until those costs are measured in the loader and complete model path.

The workflow also emitted a no-inline assembly diagnostic for the preparation and v7 functions. It confirms the prepared kernel loads the expanded scale/min bytes and retains the F16C/scale-shuffle arithmetic; the diagnostic build intentionally disables inlining and is not the assembly used for timed measurements.

**Next gate:** add a real-GGUF layer benchmark that prepares representative Q4_K tensors once, runs repeated decode-like GEMVs, and reports cold pack, warm-cache reuse, peak RSS and exact output parity against pinned GGML. Then integrate only if the end-to-end break-even is positive at realistic token counts. No tokens/s or TTFT claim is made here.


### Independent repeat of prepared-scale v7 across six runner executions (2026-12-09)

Run **48364504030** repeated the same 31-repetition, three-warmup, rotated interleaved tournament on three additional runner instances. The assembly diagnostic was also corrected to include the v7 prepared kernel; all three jobs successfully emitted its no-inline assembly index, compiled the timed binary and passed exact parity. The six-run combined sample now covers AMD EPYC 7763 (three instances), AMD EPYC 9V74 (two instances) and Intel Xeon 6975P-C (one instance).

| Runner CPU | GGML x86 median | Ronin v7 prepared | v7 improvement |
|---|---:|---:|---:|
| AMD EPYC 9V74, repeat | 0.4371 ms | **0.4076 ms** | **6.8%** |
| Intel Xeon 6975P-C, repeat | 0.4838 ms | **0.4635 ms** | **4.2%** |
| AMD EPYC 9V74, second replica | 0.4124 ms | **0.3838 ms** | **6.9%** |
| AMD EPYC 7763, replica A | 0.5319 ms | **0.4729 ms** | **11.1%** |
| AMD EPYC 7763, replica B | 0.5385 ms | **0.4741 ms** | **12.0%** |
| AMD EPYC 7763, replica C | 0.5354 ms | **0.4700 ms** | **12.2%** |

All six v7 runs beat the same-run pinned GGML x86 median; the independent interleaved medians show the same direction. Every implementation retained checksum `-7200220.217` and exact parity against the generic GGML oracle. The measured one-time prepared-scale conversion was 3.81–5.22 ms. Using the per-run GGML-minus-v7 savings, the derived fixture break-even is now approximately **75–188 repeated projections**. This range is sensitive to runner CPU and is not a production cache policy.

This is repeatable cross-vendor evidence for the prepared metadata representation on the tested CPUs, not a universal x86 guarantee. It still uses synthetic weights and a single 4096×4096 shape.

### Real-GGUF harness layout correction

The first compiled real-weight attempt (Actions **48367857209**) exposed an important harness error, not a confirmed kernel regression: `pack_q4k_tensor_view_block_major` produces `[K-block][output-row]`, but the first version indexed that vector as `[output-row][K-block]` and called the contiguous-row GEMV kernels. All three runners reproduced the mismatch (GGML x86 vs generic max abs < 9e-7; Ronin v5 first output -1.91448 vs -1.35075). No performance numbers were emitted or accepted.

The corrected harness now consumes the actual block-major representation with four-row Q8_K activation-reuse kernels, iterating K blocks and accumulating each block's four outputs. A prepared-scale v7 four-row counterpart consumes the same packed layout. This makes the benchmark test the intended mmap-pack → prepared-weight → block-major GEMV chain rather than accidentally transposing the indexing contract. The corrected revision is under test; parity remains a hard gate.

### Real GGUF layer gate (2026-12-09; PR #31)

The next experiment now uses the pinned Qwen3.5-4B Q4_K_M artifact (repository revision `8d43d97`, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`) and the real `blk.0.ffn_down.weight` tensor. The GGML reference reads the original row-major tensor directly from a read-only mmap view; the Ronin path directly packs that view into block-major storage and prepares v7 scale/min metadata. This isolates a real-weight layer GEMV without claiming full-model execution.

Important limitation: activations are deterministic synthetic values quantized to Q8_K with the pinned GGML routine, not activations captured from a forward pass. The harness requires output parity against the generic GGML oracle before timing and records direct-pack cost, scale-preparation cost, repeated GEMV latency and peak RSS.

The first three-runner attempt (Actions **48366531684**) downloaded and SHA-256-verified the model on all runners but failed during harness compilation due to a duplicate `count` declaration. It produced no valid timing artifacts. PR #31 fixes the duplicate declaration and corrects cold-cost accounting to use the first pack and first preparation measurements rather than a pack median. **The real-layer performance gate remains pending until that corrected revision completes.**


### Real GGUF full-row follow-up (2026-12-09)

The corrected real-weight harness (Actions **48369075040**, EPYC runner replica 3) now passes parity for both the block-major four-row implementation and the prepared-scale implementation: GGML x86 vs generic max abs **8.64e-7**; Ronin v5 and v7 vs generic max abs **6.84e-7**. The one completed runner measured 0.9539 ms for pinned GGML x86, 2.1739 ms for v5 and 1.8735 ms for the block-major prepared v7. This is a single-runner, single-layer result: v7 is still **1.96× slower** than GGML x86. The workflow run was cancelled before replicas 1 and 2 completed, so this is diagnostic only and not a cross-runner conclusion.

The next candidate addresses a layout/algorithm mismatch: the existing synthetic winner `dot_q4k_q8k_avx2_row_v7_prepared` keeps accumulators live across the full K dimension but expects contiguous `[output-row][K-block]` weights. The real GGUF adapter naturally emits `[K-block][output-row]` to share Q8_K activations. The harness now explicitly transposes the prepared weights to row-major, times that reorder separately, and benchmarks the full-row kernel as a fourth variant. This avoids pretending the block-major four-row loop is equivalent to the previously measured full-row kernel. Its parity, timing and extra memory/reorder cost remain pending on three runners.

No speedup claim is made from the one-runner sample. The next acceptance gate is three independent runners, parity, medians/p90, and the full-row reorder cost reported separately. Even a faster layer kernel does not establish end-to-end inference improvement.


### Three-runner real GGUF full-row result (2026-12-09)

Actions run [48370970227](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48370970227) completed successfully on three independent 4-vCPU runners using the same pinned Qwen3.5-4B Q4_K_M tensor `blk.0.ffn_down.weight` (2,560 output rows, K=9,216, 36 Q4_K blocks/row), 21 interleaved repetitions and three warmups. The four variants passed the CSV gate and numerical parity against the generic GGML oracle on every runner: GGML x86 max abs 8.64e-7; Ronin v5/v7 block-major 6.84e-7; Ronin v7 full-row 8.34e-7.

| Runner | GGML x86 | Ronin v7 full-row | Speedup |
|---|---:|---:|---:|
| Intel Xeon 6975P-C | 0.7474 ms | 0.6567 ms | 1.138× |
| AMD EPYC 7763 | 0.9162 ms | 0.8481 ms | 1.080× |
| AMD EPYC 9V74 | 0.6874 ms | 0.5399 ms | 1.273× |

The full-row candidate beat pinned GGML x86 on all three tested hosts; median of the three per-run speedup ratios is **1.138×**. In contrast, the block-major four-row v7 path remained slower than GGML on every runner (1.4352/1.8630/1.4352 ms respectively; see artifacts for exact runner CSVs). The winning algorithm is therefore the prepared full-row kernel, not the four-row block-major reuse kernel.

The row-major prepared-weight reorder cost was 1.2260/2.2445/3.7870 ms, and the extra row-major prepared copy is 13,639,680 bytes (13.64 MB). Direct mmap pack + scale preparation + row-major reorder cold cost was approximately 10.30/15.71/16.11 ms per tested layer. Dividing this one-time cost by the measured per-call savings gives a fixture-specific break-even of roughly **114/231/109 repeated projections**. This is a derived single-layer amortization estimate, not model-load time or whole-model speedup. It assumes the converted representation is retained and reused; cache policy and aggregate memory across all model layers remain open.

This is the first three-runner real-weight layer result where a Ronin path beats pinned GGML x86 consistently. It is not end-to-end inference: activations are deterministic synthetic Q8_K, only one layer is tested, and no token/s result is claimed. Next: preserve the winning full-row prepared layout through a model-weight cache, test additional real layers and shapes, then integrate the same operator into R3's minimal transformer before any R5 full-model claim.
