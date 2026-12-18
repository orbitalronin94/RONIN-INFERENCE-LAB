# MUL_MAT cost-reduction tournament: H31–H40

Status: hypotheses only. None is a performance claim until it passes the paired full-model gate.

## Fixed baseline

- Model: Qwen3.5-4B Q4_K_M, pinned revision and SHA from the benchmark workflow.
- Current promoted candidate: H05 Q4_K GEMV scheduling (2 workers, 1024-row threshold).
- Baseline engine: pinned llama.cpp commit from the same-runner workflow.
- Compare inside one GitHub Actions job, same runner/CPU affinity, same model, prompt/token inputs, thread budget and build flags.
- Alternate A/B order; at least 3 paired repetitions for screening and 5+ fresh pairs for promotion.
- Require greedy token parity on every compared step; reject speed results on any mismatch.
- Report prefill and decode separately, tokens/s, median and spread, TTFT, wall time and peak RSS.
- No kernel-only speedup may be described as a model speedup. The target gate is full-model execution; autoregressive KV-cache generation is the decisive final gate.

## Ten new hypotheses

| ID | Hypothesis | Cost targeted | Implementation sketch | Main risk / falsifier |
|---|---|---|---|---|
| H31 | Register-blocked 2/4-row Q4_K GEMV | Repeated activation loads, loop/control overhead | Compute several output rows together; load each Q8_K activation segment once and reuse across independent accumulators. Keep accumulators in registers and benchmark 2-row vs 4-row tiles. | Register pressure/spills or worse cache behavior erase reuse. |
| H32 | Per-layer activation quantization cache | Re-quantizing identical input vectors for sibling projections | Introduce an explicit immutable Q8_K activation object keyed by input-buffer generation + K + quantization format; share only across projections that consume exactly the same activation. | Incorrect reuse across changed/normalized inputs; cache bookkeeping costs more than quantization. |
| H33 | Fused Q4_K nibble decode + dot | Temporary unpacking and scalar scale/min extraction | Consume packed nibbles directly with SIMD masks/shuffles; interleave low/high nibble expansion with multiply-accumulate, without materializing a 256-element unpacked row. | Shuffle throughput or lane-crossing overhead exceeds saved loads/stores. |
| H34 | Groupwise affine correction fusion | Separate Q4_K scale and min-correction passes | Accumulate dot and Q8_K bsums in the same group loop; apply d/dmin once per block with a numerically controlled reduction order. | Floating-point ordering changes greedy output or creates extra dependency chains. |
| H35 | Persistent VNNI-friendly Q4_K panel packing | Unfriendly 144-byte block layout and repeated decode/shuffle work | Pack weights once into row-interleaved panels suited to AVX2/VNNI4; memory-map packed sidecar on later runs and retain canonical GGUF as source of truth. | Startup/storage overhead, cache/TLB pressure, or packing format not portable. |
| H36 | Cache/TLB-aware row-panel scheduler | Poor locality when streaming large projection matrices | Tile rows by measured LLC/TLB footprint; use contiguous panel ownership per worker and avoid cross-worker interleaving. | Scheduler complexity or tile size overfits one runner/model. |
| H37 | SIMD Q8_K activation quantizer | Scalar max reduction, rounding and bsums construction | Vectorize abs-max/signed-max, reciprocal scaling, nearest-even conversion and 16-value partial sums; preserve exact GGML quantization semantics. | Quantizer parity fails or the quantizer is not material in end-to-end profile. |
| H38 | Multi-token packed GEMM for prefill | Repeated weight reads from independent GEMVs | Add an M>1 path that reuses each Q4_K weight panel across several token rows; use blocked Q8_K activations and accumulate an output tile. | Small batch sizes or packing overhead make decode slower; dispatch must be shape-aware. |
| H39 | K-split reduction for narrow-N projections | Underutilized cores when output row count is too small to parallelize | Split K into cache-aligned partitions, compute private partial sums, then reduce deterministically; enable only above a measured work threshold. | Extra synchronization/reduction and memory traffic exceed added parallelism. |
| H40 | Zero/low-information activation block fast path | Multiply-accumulate work for all-zero Q8_K blocks | Detect zero activation blocks during quantization and skip corresponding Q4_K block dot; optionally use a compact active-block index when sparsity is sufficient. | Detection/index overhead exceeds skipped work on dense activations. |

## Experiment protocol

1. Profile the full-model run first and record MUL_MAT time, bytes read, Q4_K block count, quantization time, and worker utilization.
2. Select hypotheses by measured share of total runtime, not by kernel microbenchmarks.
3. Implement each candidate behind an independent runtime flag. Never combine hypotheses during screening.
4. Run all candidates against the same H05 baseline in paired, same-runner full-model jobs.
5. Promote the best reproducible candidate only after a fresh confirmation run. Merge that candidate into the working baseline before the next ten-hypothesis batch.
6. Keep the prior winner available as an explicit rollback/reference configuration.

## Promotion rule

A candidate is promoted only if:
- exact greedy parity passes for every measured output token;
- at least five fresh paired full-model comparisons complete;
- median decode throughput improves and the paired confidence interval does not overlap zero (or a stricter pre-registered threshold is met);
- prefill, TTFT, wall time and RSS show no unacceptable regression;
- the result is reproducible on a second run.

The current H05 result is a scheduling win within Ronin's own candidate set, not a win over llama.cpp: its measured single-token full-model forward was 0.7249x llama.cpp (-27.51%). It must not be presented as an overall speed victory.
