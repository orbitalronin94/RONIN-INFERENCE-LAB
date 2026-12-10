# Ronin CPU inference — hypothesis ledger

All hypotheses are evaluated on the **complete Qwen3.5-4B Q4_K_M model**, with the exact same GGUF SHA, pinned llama.cpp base, prompt order, context, seed, thread count and warm-up. Microbenchmarks are diagnostic only. No candidate is accepted from a four-prompt screen.

## Current reference

- Upstream: llama.cpp `756aea708a097e27c1aa437c4f1a2059c592ab8a`
- Model: Qwen3.5-4B Q4_K_M, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`
- Runner: GitHub-hosted Linux, 4 threads
- Existing V8 Q4_K scale/min sidecar: previous pilot was effectively neutral (decode ~1.0034x); do not treat it as a win.

## Ranked experiments

| ID | Hypothesis | Change | Main metric | Risk / falsifier |
|---|---|---|---|---|
| H1 | Q4_K/Q8_K block misses stall the inner dot loop | Software-prefetch representative cache lines from the next Q4_K weight and Q8_K activation blocks while processing the current block | Full-model decode tok/s | Reject if median gain is below noise or prefill regresses; added in V9; this patch is isolated on pristine upstream and does not include V8 |
| H2 | Repeated per-block scale extraction / shuffle setup costs more than expected | Compare V8 sidecar against a fused decode path that reads packed scales directly, with no sidecar allocation | Decode tok/s, RSS, model-load time | Reject if fewer memory bytes do not improve end-to-end decode |
| H3 | Single-row dot dispatch leaves throughput on the table for matrix-shaped projections | Prototype a multi-row Q4_K dot tile that reuses each activation block across 2–4 weight rows | Decode tok/s | Must preserve exact outputs; reject if scheduler overhead or register pressure dominates |
| H4 | The current row kernel is limited by instruction dependency chains, not bandwidth | Accumulate independent subgroups in separate AVX2 accumulators and combine at row end | Decode tok/s, cycles/token | Reject if extra registers cause spills or frequency loss |
| H5 | Static thread placement causes avoidable migration/cache disruption | Compare default scheduling with a fixed, runner-detected physical-core affinity policy | Decode tok/s variance across paired runs | Treat as runner-specific; never hard-code CPU IDs |
| H6 | Current benchmark order introduces thermal/frequency bias | Interleave baseline/candidate order and report paired per-prompt ratios, not only aggregate medians | Paired effect size and confidence interval | Measurement correction, not an engine optimization; required before accepting any speedup |

## Execution order

1. Run H1 against pristine upstream using the manual Quick Duel workflow. V9 changes only the AVX2 Q4_K loop; it deliberately does not stack the previously neutral V8 sidecar.
2. If H1 misses, retain the result as a rejected experiment and move to H2; do not stack optimizations.
3. For any promising candidate, run the 50-prompt holdout in at least five interleaved baseline/candidate pairs, then repeat on an independent runner.
4. Require exact deterministic output parity, no failed prompts, no material RSS regression, and a decode improvement whose paired confidence interval excludes 1.00x. The stretch gate remains 1.20x.
5. Merge only the measured winner. Never infer a speedup from build success or a toy kernel benchmark.

## Interpretation

- Decode is the primary target; prefill must not regress materially (screen floor 0.98x).
- TTFT and wall time are reported separately; startup/model loading is not mixed into steady-state decode.
- A 4-prompt run is only a cheap falsification screen, not merge evidence.


## 2026-12-10 compiler-screen results

The four-prompt pilot is a rejection screen only. All four prompts completed, but all four reached the 64-token generation cap, so none of these numbers is merge evidence.

| Candidate | Decode ratio | Prefill ratio | Exact output parity | Decision |
|---|---:|---:|---|---|
| V9 software prefetch | 0.9845x | 1.0127x | yes | Reject: decode regressed |
| H2 `-flto=auto` | 1.0143x | 1.0002x | yes | Advance to full holdout |
| H3 `-fno-semantic-interposition` | 0.9699x | 0.9817x | yes | Reject |
| H4 `-funroll-loops` | 0.9951x | 1.0534x | yes | Advance only to verify prefill signal |

Pilot artifacts: Quick Duel run 48519456658; compiler screen run 48519465901.
These are four-prompt smoke tests, not the 50-prompt holdout.

## Full validation protocol queued

- H2 LTO and H4 loop-unroll are tested independently against pristine upstream.
- Five paired cycles per candidate, each side running all 50 prompts with the full model resident.
- Order alternates baseline/candidate then candidate/baseline to reduce drift bias.
- 4 CPU threads, identical GGUF SHA, upstream commit, prompt order, context, seed and 192-token generation cap.
- Report per-pair decode and prefill ratios, geometric mean, 95% Student-t interval on log ratios, exact response parity, success counts, truncation counts and peak RSS.
- A candidate advances only if the decode interval excludes 1.00x, all 50 prompts succeed in every run, output parity holds and peak RSS does not regress by more than 3%.
- Any apparent winner must be repeated on a second independent hosted runner before merge. The 1.20x decode target remains the stretch goal, not an assumed result.
