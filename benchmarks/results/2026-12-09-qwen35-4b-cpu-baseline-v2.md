# Qwen3.5 4B CPU baseline v2 — 2026-12-09

**Run:** [GitHub Actions #48414330093](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48414330093)  
**Artifact:** `ronin-full-model-48414330093` (artifact ID `16340616584`)  
**Model:** `ggml-org/Qwen3.5-4B-GGUF`, revision `8d43d97`, `Qwen3.5-4B-Q4_K_M.gguf`  
**Model SHA-256:** `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`  
**Runtime:** pristine llama.cpp `756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Runner:** GitHub-hosted Ubuntu, AMD EPYC 9V45, 4 logical CPUs, 4 threads.  
**Build:** Release, `GGML_NATIVE=ON`, CPU only, GCC 15.2.0, CMake 4.5.1.  
**Workload:** 50-prompt holdout, context 2048, max 256 new tokens, temperature 0, seed 424242, reasoning mode off. The model stayed loaded for the entire holdout; it was not reloaded per prompt.

## Throughput and latency

| Measurement | Result |
|---|---:|
| llama-bench prefill (512 tokens, 3 repetitions) | **56.039 tokens/s** ± 0.115 |
| llama-bench decode (128 tokens, 3 repetitions) | **11.881 tokens/s** ± 0.197 |
| Interactive prefill median across 50 prompts | 42.806 tokens/s |
| Interactive prefill p90 | 48.186 tokens/s |
| Interactive decode median across 50 prompts | 11.601 tokens/s |
| Interactive decode p90 | 11.966 tokens/s |
| TTFT median | 1.043 s |
| TTFT p90 | 1.253 s |
| Response wall-time median | 14.530 s |
| Response wall-time p90 | 22.589 s |
| Server startup | 2.01 s |
| Peak child RSS | 11,459.03 MiB |

## Execution and integrity

- 50/50 prompts completed; 0 failed prompts.
- 8 prompts hit the 256-token generation ceiling. This is recorded as truncation, not counted as a model failure.
- The model SHA-256 matched the pinned value.
- The immutable manifest records the exact upstream SHA, model SHA, holdout SHA, runner, toolchain, threads and benchmark configuration.
- Responses were sanitized before artifact write; no automated quality score is claimed. The holdout is a throughput/latency baseline, not a quality evaluation.

## Acceptance interpretation

This establishes the clean, reproducible full-model upstream control for subsequent paired experiments. It is a single runner execution, not a general CPU ranking. Every candidate must use the same pinned upstream revision, model bytes, runner/toolchain and holdout. Compare against these numbers only as a reference; the formal gate is paired A/B on the same host and repeated runs.

The second clean repeat [48417911168](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48417911168) completed on an AMD EPYC 7763 and measured 22.005 tok/s prefill / 9.331 tok/s decode; its full metrics are in [the repeat report](2026-12-09-qwen35-4b-cpu-baseline-repeats.md). The CPU family differs from this EPYC 9V45 run, so do not average the numbers. A third pristine run remains. The older [baseline run #48280837309](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48280837309) remains historical; it used a shorter generation cap and had reasoning-retention/quality caveats.
