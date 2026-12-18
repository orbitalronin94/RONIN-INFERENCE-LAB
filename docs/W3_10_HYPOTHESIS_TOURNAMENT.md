# W3 10-hypothesis CPU execution tournament

Base: W3 winner from run 50283833518, runtime configuration `RONIN_Q4K_WORKERS=3`, `RONIN_Q4K_MIN_ROWS=1024`.
Source snapshot: `d59d0b4161480754a072b9ad32b904bf8403453bb53afe66dec9c93ecef2b89b`.
Model: Qwen3.5-4B Q4_K_M, SHA256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.
llama.cpp: `756aea708a097e27c1aa437c4f1a2059c592ab8a`.

## Ten candidates

1. W3 control: 3 workers / 1024 rows.
2. W3T512: lower threshold to 512; tests whether medium-sized projections benefit from parallel execution.
3. W3T768: intermediate lower threshold.
4. W3T1536: slightly higher threshold; avoid worker overhead on medium matrices.
5. W3T2048: higher threshold; parallelize only larger projections.
6. W3T4096: high threshold; test whether serial execution wins for most projections.
7. W2T1024: 2 workers; tests whether a smaller team reduces scheduling/oversubscription overhead.
8. W4T1024: 4 workers; tests maximum row parallelism.
9. W3T256: aggressive parallel threshold.
10. W3T3072: very high threshold; reserve parallelism for the largest projections.

## Measurement protocol

- Every candidate runs on a GitHub-hosted Ubuntu 24.04 runner pinned to CPU 0-3.
- Same pinned model, llama.cpp commit, native Rust release build, four-thread llama reference and shared token ID.
- Five alternating Ronin/llama paired repetitions per candidate.
- All five greedy next-token IDs must match; otherwise candidate is invalid.
- Rank by median Ronin tok/s and paired median ratio to llama.cpp.
- This is a runtime-configuration tournament, not yet ten source-code kernel rewrites. The winning configuration will be the base for the next code-level tournament (persistent worker pool, row partitioning, Q8_K activation reuse, Q4_K/VNNI kernel changes, scratch-buffer reuse).
- Current harness measures full-model single-token forward only; it is not autoregressive generation with KV cache.
- A winner is provisional until repeat-confirmed against W3 and llama.cpp on the same runner. Do not merge automatically.
