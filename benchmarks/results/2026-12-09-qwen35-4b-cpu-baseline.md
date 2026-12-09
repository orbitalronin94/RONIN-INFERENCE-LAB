# Qwen3.5 4B CPU baseline — 2026-12-09

**Run:** [GitHub Actions #48280837309](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48280837309)  
**Artifact:** `ronin-llm-smoke-48280837309` (artifact ID `16272103644`)  
**Artifact digest:** `sha256:0ad51f513d5727544b6f5bb3847f28513d8b05bf2c131be91ab63f6937e46f8c`  
**Model:** `ggml-org/Qwen3.5-4B-GGUF`, revision `8d43d97`, `Qwen3.5-4B-Q4_K_M.gguf`  
**Model SHA-256:** `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`  
**Runtime:** llama.cpp `756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Runner:** GitHub-hosted Ubuntu, AMD EPYC 9V45, 4 logical CPUs, 4 threads.

## Throughput evidence

| Measurement | Result |
|---|---:|
| llama-bench prompt processing (512 tokens, 3 repetitions) | 56.416 tokens/s ± 0.668 |
| llama-bench generation (128 tokens, 3 repetitions) | 12.495 tokens/s ± 0.267 |
| Interactive prefill median across 50 prompts | 50.85 tokens/s |
| Interactive decode median across 50 prompts | 11.45 tokens/s |
| Interactive response wall-time median | 15.131 s |
| Interactive response wall-time p90 | 15.904 s |
| Peak child RSS | 12,894.11 MiB |

All 50 inference subprocesses exited with code 0. The throughput measurements are valid for this exact model/runtime/runner/settings tuple. They are a single-run baseline, not a promoted ranking: repeat three independent runs before promoting speed results.

## Quality and artifact integrity caveat

**Quality result: INVALID / NOT SCORED.** The generation cap was 96 tokens and the model returned reasoning-prefixed, incomplete responses for the inspected sample. A successful process exit does not prove a usable final answer. The 50-question count is an execution count only, not a correctness score.

The artifact also contains reasoning traces in its raw response files. This is contrary to the repository's no-chain-of-thought-retention policy. Do not reuse this artifact as training data or publish its raw response files. It is retained here only as an internal throughput record pending artifact cleanup. The GitHub artifact API connection used for this work exposed download/read operations but no deletion action; a repository-owner cleanup is still required.

## Next corrective run

- Strip reasoning markers fail-closed before any artifact write.
- Treat empty/reasoning-only final responses as benchmark failure.
- Use an explicit final-answer-only instruction and a 256-token generation ceiling.
- Re-run the complete holdout; inspect sanitized outputs before quality scoring.
- Keep quality score separate from throughput. No model promotion until blind/human scoring and repeatability gates pass.
