# Qwen3.5 4B CPU baseline repeats — 2026-12-09

All runs use the same pristine upstream llama.cpp commit `756aea708a097e27c1aa437c4f1a2059c592ab8a`, the same Qwen3.5-4B Q4_K_M model SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`, 4 threads, and the same 50-prompt holdout (context 2048, max 256 new tokens, temperature 0, seed 424242). Each run loads the model once and processes the complete holdout.

Do **not** average the CPU results together: GitHub-hosted runners expose materially different CPU families. The correct comparison for any future patch is paired A/B on the same runner instance.

| Run | CPU | llama-bench prefill | llama-bench decode | Interactive median prefill | Interactive median decode | TTFT median / p90 | Wall median / p90 | Peak RSS | Prompts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [48414330093](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48414330093) | AMD EPYC 9V45 | 56.039 tok/s | 11.881 tok/s | 42.806 tok/s | 11.601 tok/s | 1.043 / 1.253 s | 14.530 / 22.589 s | 11,459 MiB | 50/50, 8 truncated |
| [48417911168](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48417911168) | AMD EPYC 7763 | 22.005 tok/s | 9.331 tok/s | 18.875 tok/s | 8.848 tok/s | 2.314 / 2.830 s | 19.541 / 30.341 s | 11,457 MiB | 50/50, 9 truncated |

Both runs had zero failed prompts and matching model SHA. No automated quality score is claimed; truncation is tracked separately from request failure.

## Interpretation

The large prefill difference is explained by different exposed CPU families and runner conditions, not by a code change: both builds use the exact same pinned upstream source and model. Keep baselines stratified by CPU family. For the actual acceptance gate, compare patched and pristine builds sequentially/interleaved on the same host, then repeat across multiple hosts. A single global tok/s number would be misleading.

A third independent pristine run is still required to complete the baseline set.
