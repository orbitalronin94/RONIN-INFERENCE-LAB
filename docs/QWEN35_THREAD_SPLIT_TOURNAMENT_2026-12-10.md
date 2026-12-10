# Qwen3.5 CPU thread-split tournament — 2026-12-10

**Purpose:** test whether the 4-vCPU runner loses decode throughput by using the same worker count for token generation and prompt/batch work.

**Control:** pristine llama.cpp 756aea708a097e27c1aa437c4f1a2059c592ab8a, Qwen3.5-4B Q4_K_M SHA-256 217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14, 50-prompt holdout, 3 warmups, 192-token cap, context 2048, deterministic sampling. Every matrix job runs its own same-runner 4/4 baseline and then one candidate configuration. All 10 jobs may run concurrently.

## Ten isolated configurations

| ID | Decode threads (-t) | Batch threads (-tb) | Question |
|---|---:|---:|---|
| H01 | 4 | 1 | Does limiting batch workers reduce contention while preserving decode parallelism? |
| H02 | 4 | 2 | Is a small batch pool better than 4/4? |
| H03 | 4 | 3 | Is there a near-full batch pool sweet spot? |
| H04 | 4 | 4 | Same-config control; measures within-job drift. |
| H05 | 3 | 1 | Does reserving CPU capacity improve the 3-thread decode path? |
| H06 | 3 | 2 | Is 3/2 a better balance on a 4-vCPU host? |
| H07 | 3 | 3 | Does a symmetric 3-thread configuration avoid oversubscription? |
| H08 | 2 | 1 | Does a smaller decode pool reduce synchronization overhead? |
| H09 | 2 | 2 | Is symmetric 2-thread execution better for short decode? |
| H10 | 1 | 1 | Establish the single-thread floor and expose thread-pool overhead. |

These are runtime scheduling hypotheses, not ten source-code patches. They are deliberately isolated from kernel changes so any result is attributable to the thread split. A configuration only earns a repeat if all 50 prompts succeed, outputs match exactly, and median decode improves; one pair is screening evidence, not acceptance.

## Source-level candidates queued separately

1. **R2 — shared packed RHS across Qwen3-Next sibling projections.** First add counters for source tensor identity, strides, target dot type, bytes and packing time. Only prototype graph-lifetime reuse if duplicate Q8_K packing is actually observed. This is the highest-priority compute-elimination investigation.
2. **R1 — x86 Q4_K × Q8_K two-row dot.** Reuse each decoded activation block across two weight rows on decode/small batches; retain the existing one-row fallback. Requires a correct nrc=2 ABI implementation and exact arithmetic tests.
3. **R4 — graph dispatch/barrier overhead.** Measure per-node time, worker wakeups and barriers on one-token decode before changing scheduling.
4. **R5 — MoE/tiled path redundancy.** Trace the exact expert matmul dispatch and prove whether repeated conversions or copies survive the tiled path.
5. **Projection fusion.** Evaluate whether the three sibling Qwen3-Next projections can share activation preparation without introducing larger weight copies or a worse fused kernel.
6. **GDN temporary layout.** Audit which reshape/view nodes are metadata-only and which nodes actually write memory; do not optimize views as if they were copies.
7. **Recurrent GDN scheduling.** Measure work per thread and chunk grain for the target decode shape before changing partitioning.
8. **Compiler LTO.** Isolated build-flag experiment, no simultaneous source changes.
9. **Loop-unroll flags.** Isolated from LTO and from runtime tuning.
10. **GDN interleaved broadcast.** Previous full-model pair showed exact output parity and 50/50 completion, but only +0.39% median decode and -0.34% prefill. Treat as inconclusive; repeat independently before deciding whether to retain it.

## Acceptance

- Never merge from one run or a microbenchmark.
- Preserve exact model SHA, upstream SHA, compiler, CPU fingerprint and prompt order.
- Compare decode and prefill separately; also retain TTFT, p50/p90 wall time, truncation, failures and peak RSS.
- Repeat a promising setting on independent runners and use paired repetitions before promotion.
- Do not combine source patches until each has independently passed the full-model gate.