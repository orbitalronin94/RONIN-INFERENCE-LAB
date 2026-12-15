# H28 — direct output for single-row decode dots

**Status:** isolated candidate; screening run pending. No speedup is claimed.

## Hypothesis

In the generic CPU `MUL_MAT` chunk path, `ggml_compute_forward_mul_mat_one_chunk()` writes each dot result to a temporary `tmp` array and then calls `ggml_deinterleave_f32()`. When `num_rows_per_vec_dot == 1`, the dot kernel already produces one contiguous float result. The temporary and deinterleave are unnecessary for that case.

H28 changes only the single-row case to pass `dst_col + ir0` directly to `vec_dot`. The multi-row path retains the existing temporary and deinterleave behavior.

## Applicability

The pinned tiled implementation declines the tiled path for a one-column input unless forced, because its normal profitability gate requires at least eight input rows. Single-token decode therefore reaches the generic CPU path targeted by this patch. Prefill with sufficiently large batches remains on the tiled path.

## Correctness constraints

- The direct path is limited to `num_rows_per_vec_dot == 1`.
- The dot kernel receives the same vector, row, and input pointers as before; only the output pointer changes from a temporary slot to its final destination.
- The multi-row interleaved output contract is unchanged.
- The full-model gate requires 50/50 successful prompts and exact response-text parity against the pristine build.

## Performance risks to inspect

Direct writes may alter cache-line ownership compared with the temporary buffer, especially at thread partition boundaries. A single baseline-first screening pair is only a correctness and signal check. Promotion requires repeated, interleaved A/B runs with decode/prefill, TTFT, wall time, RSS, and preparation cost reported separately.

## Reproduction

The isolated patch is `patches/mulmat/H28.patch`. The dedicated workflow builds the pinned upstream baseline, applies H28, incrementally rebuilds the candidate with identical portable CPU flags, and runs the same pinned Qwen3.5-4B Q4_K_M 50-prompt holdout against both binaries.

Workflow: `.github/workflows/mulmat-h28-candidate.yml`.
