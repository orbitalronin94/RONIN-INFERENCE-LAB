# RONIN INFERENCE LAB

Reproducible CPU-first benchmark suite and spec-driven foundation for a provider-neutral local-model assistant, web-research agent and opt-in training-data factory.

**Target compute:** GitHub-hosted CPU runners for ephemeral batch inference and evaluation. Actual hardware and quotas are recorded per run; there is no assumption of a persistent or unlimited free server.

## Project north star

Build a polished web assistant that can run open-weight models through replaceable runtimes, research the live web with inspectable citations, and—only with explicit user consent—turn carefully curated interactions into high-quality datasets for training our own models.

The web app, durable control plane, queue and storage are separate from ephemeral GitHub Actions workers. Runners execute bounded jobs; they are not public web servers or persistent databases.

## Source of truth: master roadmap

**[Read the complete roadmap, architecture, interface contracts, checkpoints, acceptance gates and strict Spec-Driven Development policy](docs/ROADMAP.md).**

The roadmap is normative. Features are not complete until their tests pass and evidence is linked. Work is tracked by checkpoint IDs CP-00 through CP-10; the roadmap distinguishes implemented, specified and unstarted work.

## Technical lanes

- **LLM inference:** current model tournament (Qwen3.5 4B, Granite 4.2 3B, LFM2 2.6B, MiniCPM5 15B) on pinned llama.cpp; ik_llama.cpp, mistral.rs, llama-rs, Candle and OpenVINO GenAI are additional runtime lanes. RoninCPU is an experimental SIMD kernel lab, not yet a full model runtime.
- **Image inference:** Diffusers/PyTorch CPU baseline; OpenVINO/Optimum Intel where the exact checkpoint is supported.
- **Web research:** provider-neutral search/open/extract tools, SearXNG/DDGS baseline and optional hosted providers; static extraction with browser fallback. See [web research architecture](docs/WEB_RESEARCH_ARCHITECTURE.md).
- **Training-data flywheel:** explicit opt-in → privacy/provenance checks → quality evaluation → human curation → versioned SFT/preference/tool-use datasets. Raw logs are never training data by default.

## Benchmark protocol

See [experiment matrix](docs/EXPERIMENT_MATRIX.md), [LLM matrix](configs/llm-matrix.yaml), [image matrix](configs/image-matrix.yaml), [web research config](configs/web-research.yaml) and `benchmarks/`.

Rank quality and speed separately. Report prefill/decode tokens/s, TTFT, total latency, peak RSS and quality. The balanced ranking applies a minimum quality floor; cost per runner minute is informational only.

## Constraints and honesty

- Hosted runners are ephemeral and subject to quotas, concurrency and job-duration limits.
- Model downloads/caches and artifacts do not create persistent compute.
- A durable control plane, queue, database and artifact storage are required for interactive use.
- No result is benchmarked until an actual run produces evidence.
- Missing metrics are null, never zero; failures and OOMs remain in the record.
- Public holdouts are reproducible but not blind.
- Training contribution is OFF by default and requires explicit consent.

## Quick start

1. Read the [master roadmap](docs/ROADMAP.md).
2. Read the [experiment matrix](docs/EXPERIMENT_MATRIX.md).
3. Run `python scripts/validate_holdouts.py`.
4. Run the repository validation workflow before changing benchmark/config contracts.

## Current CPU compact-model tournament

The repository now includes a **four-model, 50-question CPU tournament**: [CPU model tournament](.github/workflows/benchmark-llm-smoke.yml). It runs all candidates serially on the same GitHub-hosted CPU runner. Run it from GitHub Actions → CPU model tournament → Run workflow, selecting 1, 2 or 4 threads.

The active Q4_K_M candidates are:
- Runtime: [llama.cpp](https://github.com/ggml-org/llama.cpp), immutable commit [`756aea708a097e27c1aa437c4f1a2059c592ab8a`](https://github.com/ggml-org/llama.cpp/commit/756aea708a097e27c1aa437c4f1a2059c592ab8a).
- [Qwen3.5-4B Q4_K_M](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF), revision `8d43d97`.
- [Granite 4.2 3B Q4_K_M](https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF), revision `c40945d`.
- [LFM2 2.6B Q4_K_M](https://huggingface.co/LiquidAI/LFM2-2.6B-GGUF), revision `a759abd`; hybrid architecture, interpreted separately from dense transformers.
- [MiniCPM5 15B / 2.5B active Q4_K_M](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF), revision `9f0e57b2c67d789c4d746ea10090653fa37886c9`; sparse MoE stress test, fixed 2048-token context.

Each downloaded file's SHA-256 is calculated and retained in its run artifact. The recorded hash is a per-run integrity identifier, not an independently published upstream checksum. The first run completed the three llama-bench tests but the holdout harness failed because it passed an unsupported long CLI flag; see docs/CPU_SMOKE_BENCHMARK.md for measured results and failure analysis. The fix and 15B model are now queued for rerun.
- Performance: `llama-bench`, 512 prompt tokens, 128 generated tokens, 3 repetitions.
- Quality holdout: all 50 deterministic Spanish prompts; the CLI uses the model's instruct chat template and references are never sent to the model.

Artifacts include runner hardware, engine version, model hash, raw throughput output, structured benchmark JSON, sanitized prompt responses and a summary. No quality ranking is published until evaluator calibration and blind/human scoring pass the quality floor.

## RoninCPU experimental runtime

The custom CPU kernel lab implements scalar, AVX2 and runtime-dispatched AVX-512 Q4_0 block dot products. In a controlled three-repeat hot-cache microbenchmark on an Intel Xeon Platinum 8573C hosted runner, AVX-512 measured 4.36 ns/block vs 9.11 ns/block AVX2 and 18.69 ns/block scalar (4.29× vs scalar, 2.09× vs AVX2; matching checksums). An earlier AMD EPYC 7763 run measured AVX2 at 2.53× vs scalar; the two hosts are not directly comparable. This is **not** an end-to-end inference speedup. See [runtime research and roadmap](docs/RONIN_CPU_RUNTIME.md) and [kernel baseline](docs/RONIN_CPU_KERNEL_BASELINE.md).

See [CPU benchmark protocol](docs/CPU_SMOKE_BENCHMARK.md) for the exact run contract and limitations.

## Repository status

The repository contains benchmark specifications, candidate matrices and validation scaffolding. These are preparation artifacts, not proof that models have been benchmarked, a web app has been deployed or training has begun. Check workflow runs and linked artifacts for verified progress.
