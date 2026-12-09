# CP-01 — CPU model tournament (2.6B–15B)

## Purpose

Measure pinned models on one real GitHub-hosted CPU runner, from compact dense models through a 15B sparse MoE, and retain the complete 50-question Spanish holdout. Quality promotion still requires independent scoring.

## Immutable inputs

| Input | Value |
|---|---|
| Runner | `ubuntu-latest`; actual image/CPU/RAM captured per run |
| Runtime | `ggml-org/llama.cpp`, commit `756aea708a097e27c1aa437c4f1a2059c592ab8a` |
| Build | Release, `GGML_NATIVE=ON`, `GGML_CUDA=OFF`, tools/examples enabled |
| Model matrix | Qwen3.5 4B, Granite 4.2 3B, LFM2 2.6B, MiniCPM5 15B (MoE subgroup) |
| Revisions | Qwen `8d43d97`; Granite `c40945d`; LFM2 `a759abd`; MiniCPM5 `9f0e57b2c67d789c4d746ea10090653fa37886c9` |
| Quantization | Q4_K_M for all three candidates |
| Model SHA-256 | Calculated from downloaded immutable file and stored as `model.sha256` per run |
| Threads | 1, 2 or 4; default 4 |
| Throughput test | 512 prompt tokens, 128 generated tokens, 3 repetitions |
| Quality holdout | All 50 prompts, max 256 output tokens, fixed 2048-token context, temperature 0, seed 424242; model chat template enabled; evaluator references are not sent to the model |

The model and runtime revisions are immutable. The workflow calculates and stores the downloaded model SHA-256 for each run. A trusted pre-published digest must be added before treating this as an independent checksum-verification gate. MiniCPM5 is admitted as a separate MoE scaling subgroup: 15B total / 2.5B active, with a 9.12 GB decimal Q4_K_M file. The 2048-token context cap leaves memory headroom on the 16 GB runner.

## Run

GitHub Actions → **CPU compact-model tournament** → **Run workflow**. Choose thread count. The workflow can also run on changes to its own code and the relevant holdout.

The repository uses GitHub's codeload source archive rather than actions/checkout because the runner Git client and this repository's Git SHA-256 object format currently negotiate incompatible object hash algorithms. This workaround is scoped to downloading the public source tree; it does not change benchmark contents. All candidates run serially on the same host.

## Measurements and artifacts

- `system-info.txt`, `lscpu.txt`, `memory.txt`: actual runner environment.
- `engine-version.txt`: compiled runtime version.
- `manifest.json`: timestamp, model hash/size, thread count, selected prompt IDs and run settings.
- `llama-bench.raw.txt`: complete raw benchmark output.
- `llama-bench.json`: parsed raw JSON rows when emitted by the runtime.
- `responses.jsonl`, per-prompt `.sanitized.txt` and `.stderr.txt`: generated user-facing text is kept separate from runtime diagnostics; private reasoning traces are stripped before artifact writes.
- `summary.json`: run status and structured throughput rows.

The official `llama-bench` tool separates prompt-processing (pp) and text-generation (tg) tests and supports repeated runs with JSON output. Its measurements do not include tokenization and sampling overhead; interactive response timing is therefore also retained from `llama-cli`.

## Quality policy

The tournament runs each pinned model serially on one runner (Qwen3.5 4B, Granite 4.2 3B, LFM2 2.6B, MiniCPM5 15B) and stores sanitized responses alongside evaluator references/rubrics for offline scoring. llama.cpp loads the model's embedded chat template by default; -st runs exactly one noninteractive conversation turn. The references are **not** included in model prompts. No automatic correctness score is claimed yet; do not rank or promote a model until calibrated blind/human scoring.

Next CP-01 increments:
1. Complete all four model runs and inspect compatibility, memory and output validity; keep dense and MoE scorecards separate.
2. Run three repetitions per model for promoted speed results.
3. Add a calibrated evaluator with category-level scoring and human spot checks.
4. Repeat the same model artifact across admitted engines, then add additional pinned models/quantizations.
5. Publish median/p90, quality, latency, throughput and peak memory separately; keep a minimum quality floor for balanced rankings.

## First measured run — 2026-12-09 (run 48291331857)

The runtime built successfully and llama-bench completed three repetitions for prefill (512 tokens) and decode (128 tokens), at four threads on an AMD EPYC 9V74 runner (4 logical CPUs, 15.6 GiB RAM). These are llama.cpp baseline measurements, not RoninCPU measurements.

| Model | Prefill avg tok/s | Decode avg tok/s | Peak child RSS |
|---|---:|---:|---:|
| Qwen3.5 4B Q4_K_M | 34.14 | 9.84 | 4.57 GiB |
| Granite 4.2 3B Q4_K_M | 49.35 | 14.88 | 3.65 GiB |
| LFM2 2.6B Q4_K_M | 66.21 | 20.09 | 2.69 GiB |

All three llama-bench runs produced low-variance three-repeat results. The conversational holdout did not run: the harness passed the long --conversation flag, which this pinned CLI rejected (invalid argument: --conversation). Therefore all 150 prompt attempts failed before inference; this is a harness/CLI flag mismatch, not evidence that the models are incompatible. The workflow now omits the removed conversation-mode flag, uses the documented single-turn mode -st with the model's embedded chat template, captures stdout separately from diagnostics, disables inherited stdin, and caps the generation context at 2048. The rerun must confirm this correction before any quality evaluation.

The observed baseline suggests a useful speed/memory ladder, but no model is promoted: LFM2 uses a different hybrid architecture, and no response-quality data exists yet.

## Failure handling

Build failure, checksum mismatch, model load failure, OOM, timeout and partial prompt failure remain visible as failed/partial runs. Do not silently retry with a different model, quantization, context, resolution or thread count. Attach raw logs and record the failure reason before changing the spec.

## References

- llama.cpp benchmark tool documentation: https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench
- Qwen3.5 4B GGUF: https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF
- Granite 4.2 3B GGUF: https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF
- LFM2 2.6B GGUF: https://huggingface.co/LiquidAI/LFM2-2.6B-GGUF
- MiniCPM5 15B GGUF: https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF
- MiniCPM5 llama.cpp support: https://github.com/ggml-org/llama.cpp/pull/32644
