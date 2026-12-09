# CP-01 — First CPU smoke benchmark

## Purpose

Prove the end-to-end path on a real GitHub-hosted CPU runner before expanding the model/runtime matrix. This is a pipeline and compatibility smoke, not the final quality tournament.

## Immutable inputs

| Input | Value |
|---|---|
| Runner | `ubuntu-latest`; actual image/CPU/RAM captured per run |
| Runtime | `ggml-org/llama.cpp`, commit `ad10e73` |
| Build | Release, `GGML_NATIVE=ON`, `GGML_CUDA=OFF`, tools/examples enabled |
| Model | `bartowski/Qwen2.5-0.5B-Instruct-GGUF` |
| Model revision | `21ef230` |
| File | `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` |
| Model SHA-256 | `6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653` |
| Threads | 1, 2 or 4; default 4 |
| Throughput test | 512 prompt tokens, 128 generated tokens, 3 repetitions |
| Quality smoke | 5 prompts, one per available category where possible, max 96 output tokens, temperature 0, seed 424242 |

The model download is rejected unless the file SHA-256 matches. The runtime and model revisions are recorded in the workflow and must not be changed without a spec update.

## Run

GitHub Actions → **CPU LLM smoke benchmark** → **Run workflow**. Choose thread count. The workflow can also run on changes to its own code and the relevant holdout.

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

The five-prompt pilot stores model responses alongside evaluator references/rubrics for later review. The references are **not** included in model prompts. No automatic correctness score is claimed in this smoke test. Do not rank or promote a model from these five samples.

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
