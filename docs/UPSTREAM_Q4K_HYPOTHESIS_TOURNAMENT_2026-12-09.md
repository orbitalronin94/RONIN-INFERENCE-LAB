# Upstream Q4_K hypothesis tournament — 2026-12-09

**Run:** [GitHub Actions 48412012881](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48412012881)  
**Status:** 3/3 runner jobs completed successfully; all tested variants produced matching checksums.  
**Upstream:** `ggml-org/llama.cpp@756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Workload:** synthetic Q4_K × Q8_K projection, 4096 rows × K=4096, 16 Q4_K blocks per row, 31 measured repetitions.  
**Comparison:** interleaved candidate-vs-upstream timings on the same runner, with rotated order. This is kernel evidence, not full-model throughput.

## Primary result: prepared full-row V7

The V7 prepared-scale AVX2 kernel beat the pinned upstream x86 Q4_K × Q8_K kernel on all three runners in the interleaved comparison.

| Runner CPU | Upstream median | Ronin V7 median | Speedup |
|---|---:|---:|---:|
| AMD EPYC 9V74 | 0.4230 ms | 0.3940 ms | 1.074× |
| AMD EPYC 7763 | 0.6108 ms | 0.5666 ms | 1.078× |
| AMD EPYC 9V74 | 0.4221 ms | 0.3974 ms | 1.062× |

- Median speedup across the three runner measurements: **1.074×**.
- Range: **1.062×–1.078×**.
- All three variants returned the same aggregate checksum: `-7200220.217`.
- All three workflow jobs completed successfully, including parity and timing.

## Preparation cost and memory

| Runner | Scale preparation | Warm-call saving | Approx. break-even calls |
|---|---:|---:|---:|
| EPYC 9V74 | 4.07 ms | 0.0290 ms | 140 |
| EPYC 7763 | 5.26 ms | 0.0442 ms | 119 |
| EPYC 9V74 | 3.98 ms | 0.0247 ms | 161 |

The current harness allocates a separate prepared sidecar of **9,699,328 bytes (~9.25 MiB)** while the original 9,437,184-byte GGUF tensor remains mapped. The sidecar is 102.8% of the original tensor size. The earlier +262,144-byte figure was only the difference between the two representation sizes; it was **not** the incremental memory footprint. Preparation is not free. The rough break-even estimate is about 119–161 invocations of this same projection, median about 140.

## Other hypotheses

| Variant | Observation | Decision |
|---|---|---|
| V7 pre-unpacked scales | 1.062×–1.078× in interleaved A/B | **Keep for full-model validation** |
| V5 F16C scale shuffle | 1.078× on EPYC 7763, but 0.927×–0.936× on the two EPYC 9V74 runs | CPU-specific only; do not make default |
| AVX-512 VNNI row kernel | About 2.5× slower than upstream x86 on both VNNI-capable runners | Reject this implementation |
| 2-row shared-Q8 path | Materially slower than upstream on all three | Reject as current replacement |
| V3 FP16 table | Slower than upstream in all three interleaved comparisons | Reject as current replacement |
| V6 F16C broadcast | Slower than upstream in all three interleaved comparisons | Reject as current replacement |

The VNNI result is particularly important: instruction-set availability does not imply a faster kernel. The current Ronin VNNI implementation is a regression against upstream and must not be dispatched.


## Independent repeat: second three-runner tournament

A second completed three-runner run [48412789821](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48412789821) repeated the same synthetic 4096×4096 projection and 31 measured repetitions per variant. V7 again beat the interleaved upstream x86 result on all three runners:

| Runner | Upstream interleaved median | V7 interleaved median | Speedup |
|---|---:|---:|---:|
| EPYC 9V74 | 0.3049 ms | 0.2894 ms | 1.054× |
| EPYC 7763 | 0.6516 ms | 0.6202 ms | 1.051× |
| EPYC 9V74 | 0.4321 ms | 0.3990 ms | 1.083× |

Median repeat speedup: **1.054×**. All three checksums still match. This second sample is more conservative than the first and supports a repeatable warm-kernel improvement of roughly 5–8%, not a whole-model claim. Preparation in this run was about 3.05–4.92 ms. The full prepared sidecar is about 9.70 MB per tested tensor; the earlier +262,144-byte delta did not account for the original mapped tensor remaining present. The first and second runs therefore agree on direction, but full-model integration still needs a separate measured win.

## Third synthetic repeat and independent block-parity test

The updated workflow [run 48417847204](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48417847204) added an independent 10,000-block Q4_K × Q8_K reference test for V7. All three runners passed that test and the synthetic projection benchmark again showed a warm V7 win:

| Runner | Upstream median | V7 median | Speedup |
|---|---:|---:|---:|
| EPYC 7763 | 0.6049 ms | 0.5637 ms | 1.073× |
| EPYC 7763 | 0.6114 ms | 0.5720 ms | 1.069× |
| EPYC 9V74 | 0.4280 ms | 0.3910 ms | 1.095× |

Median speedup: **1.073×**. All checksums matched. This increases confidence in the synthetic microkernel result, but it does not resolve the separate real-GGUF parity failure recorded below. The independent random-block test's tolerance is 0.5% relative; it must not be mistaken for real-tensor or full-model validation.

## Real-GGUF validation: first attempts invalidated by harness initialization

The first real-weight Qwen3.5 attempts (runs [48415965972](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48415965972) and [48419644209](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48419644209)) reported an apparent V7 parity failure on `blk.20.ffn_down.weight`. Debugging showed the standalone harness had not called `ggml_cpu_init()`. Upstream GGML's Q4_K kernels use CPU FP16 lookup tables initialized there; without initialization, upstream returned zero while V7 and the independent scalar oracle returned 2.74774. Those runs are invalid and do **not** establish a V7 correctness failure or a speed result.

The harness now calls `ggml_cpu_init()` before invoking upstream kernels and compares upstream x86, upstream generic, an independent scalar row oracle and V7. Run [48420237579](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420237579) is the corrected real-weight diagnostic. Until it completes and passes parity, no real-weight speed claim or runtime integration is allowed.

The independent Q4_K reference test also exercises V7 on 10,000 random blocks and FP16 edge cases; it passed on all three runners at the documented 0.5% numerical tolerance. The dispatch test now keeps AVX2 selected instead of the slower VNNI candidate.

## Corrected real-GGUF weight A/B: V7 passes on one runner

The corrected harness [run 48420237579](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420237579) calls `ggml_cpu_init()` before invoking upstream kernels. On an Intel Xeon Platinum 8573C, it passed parity against both upstream x86 and upstream generic on three real Qwen3.5 Q4_K tensors. The prior apparent failure was caused by the uninitialized upstream FP16 tables, not by V7.

| Real tensor | Rows × K | Upstream median | V7 median | Speedup | Prep | Full sidecar bytes | Break-even |
|---|---:|---:|---:|---:|---:|---:|---:|
| `blk.20.ffn_down.weight` | 2560 × 9216 | 0.8551 ms | 0.7995 ms | **1.069×** | 3.18 ms | 13,639,680 | 57 calls |
| `blk.23.ffn_up.weight` | 9216 × 2560 | 0.9892 ms | 0.8875 ms | **1.115×** | 2.65 ms | 13,639,680 | 26 calls |
| `blk.23.ffn_gate.weight` | 9216 × 2560 | 0.9258 ms | 0.8969 ms | **1.032×** | 2.60 ms | 13,639,680 | 90 calls |

Maximum absolute error was about (2\times10^{-6}); RMS relative error rounded to zero at the report precision. Checksums matched to the shown precision. Median warm speedup across the three tensors: **1.069×**.

This is now a valid real-weight projection win, but still one CPU runner and deterministic synthetic Q8_K activations. It does not include actual model activations, GGML graph scheduling, cache lookup/lifetime, prefill/decode mix or end-to-end tokens/s. Next gate: repeat the real-weight A/B on three runners, then prototype a model-owned bounded prepared cache and run paired full-model A/B. No runtime patch is promoted yet.

## Three-runner real-GGUF repeat: nine wins

The three-runner repeat [run 48420739479](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420739479) passed parity and beat upstream on all nine real-tensor comparisons (three tensors × three runners). The model weights were real Qwen3.5 Q4_K GGUF bytes; Q8_K activations remained deterministic synthetic inputs.

| Runner | Tensor | Warm speedup | Prep |
|---|---|---:|---:|
| EPYC 9V74 (1) | `blk.20.ffn_down` | **1.289×** | 3.84 ms |
| EPYC 9V74 (1) | `blk.23.ffn_up` | **1.063×** | 3.32 ms |
| EPYC 9V74 (1) | `blk.23.ffn_gate` | **1.076×** | 3.36 ms |
| EPYC 9V74 (2) | `blk.20.ffn_down` | **1.147×** | 3.36 ms |
| EPYC 9V74 (2) | `blk.23.ffn_up` | **1.067×** | 3.00 ms |
| EPYC 9V74 (2) | `blk.23.ffn_gate` | **1.069×** | 3.16 ms |
| EPYC 7763 | `blk.20.ffn_down` | **1.059×** | 3.73 ms |
| EPYC 7763 | `blk.23.ffn_up` | **1.026×** | 3.07 ms |
| EPYC 7763 | `blk.23.ffn_gate` | **1.048×** | 3.01 ms |

Median across all nine comparisons: **1.067×**; range **1.026×–1.289×**. By tensor, the three-runner median speedups were 1.147× (ffn_down), 1.063× (ffn_up) and 1.069× (ffn_gate). Maximum absolute error remained about 1e-6–2e-6, and checksums matched to reported precision. Break-even after preparation ranged from about 25 to 90 invocations.

**Memory note:** the raw artifact has a legacy `extra_bytes` column that reports only `prepared_bytes - source_bytes`. It is not incremental allocation. The actual prepared sidecar is **13,639,680 bytes per tensor**, while the original mapped source is 13,271,040 bytes. Use `prepared_bytes` as the sidecar allocation. The benchmark source has been corrected for future runs.

This is strong real-weight projection evidence across two CPU families, but it is still not an end-to-end llama.cpp result: activations are synthetic and the full model graph/cache/scheduler are not included. Next: benchmark a scale-only sidecar to reduce memory, then integrate only the winning representation behind the upstream GGML operation and measure paired full-model tokens/s, latency and RSS.

## V8 scale-only sidecar: independent parity gate passed

The scale-only V8 kernel stores only the 16 unpacked scale/min bytes per Q4_K block and reuses the original mapped Q4_K block for `d`, `dmin` and `qs`. Its sidecar is 16 bytes/block (estimated 1,474,560 bytes for the real tensors above, versus 13,639,680 bytes for the full V7 copy).

The independent 10,000-random-block reference test passed for both V7 and V8 on all three runners in [run 48421841811](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48421841811). This is correctness-only evidence for V8; no V8 real-tensor or speed result exists yet. The next benchmark compares upstream, full-copy V7 and scale-only V8 on the same real Q4_K tensors with interleaved timing.

## V8 scale-only real-GGUF A/B: nine wins, lower memory

The three-runner comparison [run 48422329821](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48422329821) measured upstream, full-copy V7 and scale-only V8 on the same three real Qwen3.5 Q4_K tensors. V8 passed parity and beat upstream in **all nine** tensor/runner comparisons. It stores only the 16 unpacked scale/min bytes per block and reuses the original Q4_K data.

| Runner | Tensor | V7 speedup | V8 speedup | V8 prep | V8 sidecar |
|---|---|---:|---:|---:|---:|
| EPYC 9V74 | `blk.20.ffn_down` | 1.148× | **1.121×** | 0.95 ms | 1,474,560 B |
| EPYC 9V74 | `blk.23.ffn_up` | 1.059× | **1.052×** | 0.93 ms | 1,474,560 B |
| EPYC 9V74 | `blk.23.ffn_gate` | 1.054× | **1.043×** | 0.85 ms | 1,474,560 B |
| EPYC 7763 (1) | `blk.20.ffn_down` | 0.940× | **1.095×** | 0.99 ms | 1,474,560 B |
| EPYC 7763 (1) | `blk.23.ffn_up` | 0.957× | **1.095×** | 0.86 ms | 1,474,560 B |
| EPYC 7763 (1) | `blk.23.ffn_gate` | 0.961× | **1.074×** | 0.99 ms | 1,474,560 B |
| EPYC 7763 (2) | `blk.20.ffn_down` | 0.899× | **1.042×** | 1.11 ms | 1,474,560 B |
| EPYC 7763 (2) | `blk.23.ffn_up` | 0.951× | **1.077×** | 0.81 ms | 1,474,560 B |
| EPYC 7763 (2) | `blk.23.ffn_gate` | 0.917× | **1.062×** | 0.99 ms | 1,474,560 B |

V8 median speedup across all nine comparisons: **1.074×**; range **1.042×–1.121×**. Maximum absolute error was about 1e-6–2e-6 and checksums matched. Preparation ranged from 0.81 to 1.11 ms; estimated break-even ranged from about 12 to 33 calls.

The V8 sidecar is 1,474,560 bytes per 13,271,040-byte source tensor (11.11%), versus 13,639,680 bytes for the full-copy V7 sidecar. V7 is faster on EPYC 9V74 but loses on EPYC 7763; V8 is consistently faster on both CPU families and uses 9.25× less sidecar memory. **V8 is now the preferred integration candidate.**

This remains a real-weight projection benchmark with deterministic synthetic Q8_K activations. It is not yet a full-model result. Next: integrate V8 behind the existing GGML Q4_K operation boundary, preserve upstream as default/fallback, and run paired complete-model prefill/decode, TTFT, p50/p95 and peak-RSS A/B.

## Memory accounting correction and next optimization

The table above reports the **full sidecar allocation**, not a net difference. For each real tensor the original mapped bytes are 13,271,040 and the prepared sidecar is 13,639,680 bytes. The earlier 368,640-byte value was only the difference between these sizes and understated incremental memory by a factor of about 37. The same correction applies to the synthetic +262,144-byte figure: the sidecar is 9,699,328 bytes, not 262,144 bytes.

This full-copy representation is too expensive to promote as-is. The next candidate is a **scale-only sidecar**: store just the 16 unpacked scale/min bytes per Q4_K block and read `d`, `dmin` and `qs` from the original mapped tensor. Its estimated sidecar would be 1,048,576 bytes for the synthetic 4096×4096 tensor and 1,474,560 bytes for the tested real tensors. These are size calculations, not measured results. Implement and benchmark this layout; if it loses the speedup or cannot keep memory bounded, discard V7.

## Speed-only promotion rule

No candidate is merged into the maintained llama.cpp fork unless paired complete-model inference is faster after charging preparation, cache, memory and cold-start costs. Any candidate that loses, is statistically inconclusive, or causes a material regression in prefill/decode, latency or memory is rejected. Only individually winning candidates may be combined; combinations must pass the full A/B gate again.

## Interpretation

This is the first three-runner, same-host interleaved win for a Ronin Q4_K kernel directly against the pinned upstream GGML x86 implementation. The result is consistent but modest: approximately 5–8% faster warm projection latency.

It is **not** evidence of a 5–8% whole-model speedup. The benchmark uses a synthetic projection and does not include GGUF loading, model graph scheduling, cache lifecycle, prefill/decode mix or end-to-end request latency. The V7 prepared representation also needs a lifetime-safe per-tensor cache/sidecar before integration.

## Full-model diagnostic attempt

The separate VNNI full-model run [48411674000](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48411674000) did not produce throughput measurements. The pristine build completed `llama-bench` but the workflow then requested a non-existent `llama-cli` target and stopped before the patched build or A/B. This is a workflow target error, not a model-performance result. The workflow has since been corrected to build `llama-server` and use the persistent server benchmark script. Since the VNNI kernel is already a clear microbenchmark regression, it is not the next integration candidate.

## Next gates

1. Run `.github/workflows/benchmark-q4k-real-tensor.yml`: compare V7 against pinned upstream on the largest real Qwen3.5 Q4_K projection tensors, using identical deterministic synthetic Q8_K activations for both kernels.
2. If the real-weight projection A/B wins repeatably, design and test a bounded, lifetime-safe per-tensor prepared-scale cache, including model-unload invalidation, non-AVX2 fallback and cold-start/memory accounting. If it loses or is inconclusive, stop.
3. Only after those gates pass, create an isolated llama.cpp patch and run paired complete-model prefill/decode, TTFT, p50/p95 and peak-RSS tests with the persistent server holdout.
4. Promote only if full-model performance improves net of every cost without output/correctness regression. Otherwise delete the candidate and keep upstream unchanged.
