# Qwen3.5-4B native decode tournament — 2026-12-09

## Result

The ten-way native Ronin-vs-llama.cpp experiment completed with 10/10 valid paired results. It did **not** produce a win. The best native configuration was still substantially slower than llama.cpp.

| Rank | Configuration | Ronin tok/s | llama.cpp tok/s | Ronin / llama |
|---:|---|---:|---:|---:|
| 1 | VNNI, 4 threads | 3.06 | 10.14 | 0.3020× |
| 2 | Auto, 2 threads | 2.61 | 8.81 | 0.2959× |
| 3 | VNNI, 2 threads | 2.68 | 10.06 | 0.2668× |
| 4 | AVX2 row, 4 threads | 2.43 | 10.20 | 0.2385× |
| 5 | AVX2 four-row, 4 threads | 2.96 | 12.77 | 0.2316× |
| 6 | Auto, 4 threads | 1.73 | 9.89 | 0.1749× |
| 7 | Scalar, 4 threads | 1.47 | 9.25 | 0.1594× |
| 8 | Auto, 1 thread | 1.12 | 7.92 | 0.1418× |
| 9 | VNNI, 1 thread | 1.13 | 8.11 | 0.1397× |
| 10 | AVX2 four-row, 1 thread | 0.85 | 8.95 | 0.0947× |

Source: [GitHub Actions run 48403172935](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48403172935), artifact `qwen35-10way-ranking`.

## Measurement contract

- Model: Qwen3.5-4B Q4_K_M, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.
- llama.cpp source: `756aea708a097e27c1aa437c4f1a2059c592ab8a`.
- Each matrix configuration ran its Ronin path and llama reference sequentially on the same runner, using the same token replay and four-thread llama reference context.
- Eight trials per configuration, eight replay passes per trial, 72 teacher-forced tokens per trial; trial order alternated.
- This is a short decode-throughput harness, not a 50-prompt server/interactive holdout. The ten configurations ran on separate runner instances, so cross-configuration rankings can include runner variation; each within-job Ronin/llama ratio is the paired comparison.

## Profile clue

The best VNNI/4-thread profile reported approximately 288 ms in transformer layers plus 13.8 ms in the output head for the profiled token. In recurrent layers, projection time was roughly 5.2 ms, SSM recurrence roughly 0.24 ms, SSM output projection roughly 1.69 ms and FFN roughly 1.8 ms. This indicates that the recurrence itself is not the primary bottleneck; dense Q4_K projections and the FFN dominate the native implementation.

The native code also performs its own Q8_K activation quantization and OpenMP row scheduling. Those are additional implementation differences versus GGML and are not suitable for isolating the Q4_K kernel in a production engine.

## Decision

- Reject the native Qwen3.5 execution path as the production runtime. Preserve it as a correctness/profile oracle.
- Do not launch another native kernel tournament.
- The next experiment is deliberately smaller: patch only the existing upstream x86 `ggml_vec_dot_q4_K_q8_K` operation with a runtime-dispatched AVX-512 VNNI implementation.
- Keep upstream's AVX2 and generic fallbacks, scheduler ABI and `nrows=1` contract unchanged.
- Compare pristine and patched upstream builds on the same runner and exact GGUF. The candidate is accepted only if full-model decode improves, prefill does not materially regress, and deterministic smoke outputs remain identical.

A 0.302× native result is a failed performance experiment, not a reason to abandon the upstream-first strategy.
