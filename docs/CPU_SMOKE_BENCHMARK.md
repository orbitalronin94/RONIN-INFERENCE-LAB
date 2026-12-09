# CP-01 — First CPU smoke benchmark

## Purpose

Measure a pinned current model on a real GitHub-hosted CPU runner and retain the complete 50-question Spanish holdout. This is the first reproducible baseline, not the final multi-model tournament.

## Immutable inputs

| Input | Value |
|---|---|
| Runner | `ubuntu-latest`; actual image/CPU/RAM captured per run |
| Runtime | `ggml-org/llama.cpp`, commit `756aea708a097e27c1aa437c4f1a2059c592ab8a` |
| Build | Release, `GGML_NATIVE=ON`, `GGML_CUDA=OFF`, tools/examples enabled |
| Model | `ggml-org/Qwen3.5-4B-GGUF` |
| Model revision | `8d43d97` |
| File | `Qwen3.5-4B-Q4_K_M.gguf` |
| Model SHA-256 | Calculated from downloaded immutable file and stored as `model.sha256` per run |
| Threads | 1, 2 or 4; default 4 |
| Throughput test | 512 prompt tokens, 128 generated tokens, 3 repetitions |
| Quality holdout | All 50 prompts, max 96 output tokens, temperature 0, seed 424242; evaluator references are not sent to the model |

The model and runtime revisions are immutable. The workflow calculates and stores the downloaded model SHA-256 for each run. A trusted pre-published digest must be added before treating this as an independent checksum-verification gate.

## Run

GitHub Actions → **CPU LLM full-holdout benchmark** → **Run workflow**. Choose thread count. The workflow can also run on changes to its own code and the relevant holdout.

The repository uses GitHub's codeload source archive rather than `actions/checkout` because the runner Git client and this repository's Git SHA-256 object format currently negotiate incompatible object hash algorithms. This workaround is scoped to downloading the public source tree; it does not change benchmark contents.

## Measurements and artifacts

- `system-info.txt`, `lscpu.txt`, `memory.txt`: actual runner environment.
- `engine-version.txt`: compiled runtime version.
- `manifest.json`: timestamp, model hash/size, thread count, selected prompt IDs and run settings.
- `llama-bench.raw.txt`: complete raw benchmark output.
- `llama-bench.json`: parsed raw JSON rows when emitted by the runtime.
- `responses.jsonl` and per-prompt `.raw.txt`: raw generations, wall time and parsed prefill/decode rates.
- `summary.json`: run status and structured throughput rows.

The official `llama-bench` tool separates prompt-processing (pp) and text-generation (tg) tests and supports repeated runs with JSON output. Its measurements do not include tokenization and sampling overhead; interactive response timing is therefore also retained from `llama-cli`.

## Quality policy

The 50-question tournament runs one isolated job per pinned model (Qwen3.5 4B, Granite 4.2 3B, LFM2 2.6B) and stores sanitized responses alongside evaluator references/rubrics for offline scoring. Each run uses llama.cpp conversation mode so the model's instruct chat template is applied. The references are **not** included in model prompts. No automatic correctness score is claimed in this smoke test. Do not rank or promote a model from these five samples.

Next CP-01 increments:
1. Confirm this workflow completes on the hosted runner and retain its artifact.
2. Run the full 50-question holdout with three repetitions where affordable.
3. Add a calibrated evaluator with category-level scoring and human spot checks.
4. Repeat the same model artifact across admitted engines, then add additional pinned models/quantizations.
5. Publish median/p90, quality, latency, throughput and peak memory separately; keep a minimum quality floor for balanced rankings.

## Failure handling

Build failure, checksum mismatch, model load failure, OOM, timeout and partial prompt failure remain visible as failed/partial runs. Do not silently retry with a different model, quantization, context, resolution or thread count. Attach raw logs and record the failure reason before changing the spec.

## References

- llama.cpp benchmark tool documentation: https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench
- Qwen2.5 0.5B GGUF model card: https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF
