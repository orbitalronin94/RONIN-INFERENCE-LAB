# H21 — static chunk assignment for Q4_K single-token decode

**Status:** isolated candidate; not yet compiled or benchmarked. No speedup is claimed.

## Hypothesis

The generic CPU `MUL_MAT` path uses a shared atomic chunk counter when there are at least four chunks per worker. For single-token Q4_K decode on non-NUMA systems, each output row has the same K dimension and uses the same Q4_K × Q8_K dot path. The row chunks are therefore close to uniform in cost.

H21 assigns contiguous chunks statically to workers for this narrow case. This removes repeated `atomic_fetch_add` operations from the per-chunk scheduling loop. All other types, multi-column operations, multi-row dot kernels, NUMA systems, and low-chunk-count cases retain upstream's dynamic or existing fallback behavior.

## Guard conditions

- `src0->type == GGML_TYPE_Q4_K`
- one input column (`nr1 == 1`)
- one row per dot (`vec_dot_num_rows == 1`)
- at least four chunks per worker
- non-NUMA runner

## Risks

Static contiguous partitioning assumes uniform row cost. It may underperform if memory placement, row alignment, or the CPU's cache topology makes dynamic work stealing beneficial. It also retains the existing graph barrier and initial chunk-counter setup; the hypothesis targets repeated atomics only.

## Acceptance

The candidate must compile against the pinned upstream commit, pass the 50-prompt Qwen3.5-4B holdout with exact response parity, and then survive repeated interleaved baseline/candidate measurements. Report decode and prefill separately. Do not promote based on this first screening run.

Patch: `patches/mulmat/H21.patch`.
