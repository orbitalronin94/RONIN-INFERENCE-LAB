# Engine trimming hypotheses — 2026-12-10

**Branch:** `experiment/q4k-prefetch-hypotheses`  
**Upstream control:** `ggml-org/llama.cpp@756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Model:** Qwen3.5-4B Q4_K_M, SHA256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`  
**Workload:** same ordered 50-prompt holdout, 4 decode threads / 4 batch threads, 192 max new tokens.  
**Workflow:** `.github/workflows/engine-trim-hypotheses.yml`

## Purpose

This tournament separates two different kinds of trimming:

1. **Actual source-path elimination:** remove an operation or memory materialization from the model execution graph while preserving semantics.
2. **Compiler/code-generation trimming:** ask GCC to remove indirection, frame bookkeeping, or redundant whole-program boundaries without changing llama.cpp source algorithms.

Do not describe the compiler variants as proof of duplicated model computation. They are low-risk screening experiments. T01 is the only source-level graph change in this first batch.

## Ten isolated candidates

| ID | Hypothesis | Change |
|---|---|---|
| T01 | Avoid Q/K repeat materialization | Apply the isolated CPU GDN interleaved-broadcast patch; removes two Q/K `REPEAT` outputs in Qwen3-Next while retaining interleaved head mapping |
| T02 | Whole-program visibility | GCC `-flto=auto` |
| T03 | Remove semantic interposition | `-fno-semantic-interposition` |
| T04 | Avoid PLT indirection | `-fno-plt` |
| T05 | Remove frame-pointer bookkeeping | `-fomit-frame-pointer` |
| T06 | Loop unrolling | `-funroll-loops` |
| T07 | LTO + no semantic interposition | Combined T02/T03 |
| T08 | LTO + no PLT | Combined T02/T04 |
| T09 | LTO + omit frame pointer | Combined T02/T05 |
| T10 | LTO + loop unrolling | Combined T02/T06 |

Every job builds pristine upstream and one isolated candidate on the same runner, then runs the full model against the identical holdout. The report includes decode/prefill throughput, TTFT, wall time, RSS, completion, truncation, and exact response parity. Binary size is also recorded as a secondary signal, not a speed proxy.

## Important limits

- T01 is CPU-only. Do not promote it to a general multi-backend patch until CUDA, Metal, Vulkan, and SYCL semantics are audited.
- T02–T10 are compiler flag tests, not hand-written algorithmic simplifications. Flags may be neutral or slower; do not combine them before isolated evidence.
- The paired order is baseline first, candidate second. A winner must be repeated in an independent paired run with exact output parity and all 50 prompts successful.
- A single positive run is a screening result, not a merge decision. Small deltas are likely noise.
- No candidate is allowed to replace the upstream control or be merged to main based on binary size, a microbenchmark, or a single lucky run.

## Next source-level work (not yet implemented by this workflow)

1. Instrument CPU RHS packing by source tensor identity, shape/strides, target dot type, bytes, and time. Specifically test whether Qwen3-Next sibling projections `wqkv`, `wqkv_gate`, and `ssm_beta_alpha` independently pack the same `cur` activation to Q8_K.
2. If duplicate packing is material, prototype graph-lifetime packed-RHS reuse with strict lifetime, alias, and concurrency rules.
3. Prototype x86 Q4_K × Q8_K two-row decode dot kernel; update both the kernel and CPU trait, preserve one-row fallback, and test arithmetic tails.
4. Only then run the same full-model parity/performance gate.

**Current status:** workflow committed; no performance result is implied until GitHub Actions artifacts are inspected.
