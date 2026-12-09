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

- **LLM inference:** llama.cpp, ik_llama.cpp, mistral.rs, llama-rs; Candle exploratory; OpenVINO GenAI only for verified model/runtime combinations.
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

## First executable CPU benchmark

The repository now includes a first **pilot** workflow: [CPU LLM smoke benchmark](.github/workflows/benchmark-llm-smoke.yml). Run it from GitHub Actions → CPU LLM smoke benchmark → Run workflow, selecting 1, 2 or 4 threads.

The pilot now targets a current 4B model rather than treating the earlier 0.5B Qwen2.5 smoke-control as a quality candidate. The pilot pins:
- Runtime: [llama.cpp](https://github.com/ggml-org/llama.cpp), immutable commit [`756aea708a097e27c1aa437c4f1a2059c592ab8a`](https://github.com/ggml-org/llama.cpp/commit/756aea708a097e27c1aa437c4f1a2059c592ab8a).
- Model: [Qwen3.5-4B Q4_K_M](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF), immutable model revision `8d43d97`; SHA-256 is calculated and retained in each run artifact.
- Performance: `llama-bench`, 512 prompt tokens, 128 generated tokens, 3 repetitions.
- Quality smoke: five deterministic prompts sampled across holdout categories; raw outputs and references are stored separately in the artifact, and references are never sent to the model.

Artifacts include runner hardware, engine version, model hash, raw throughput output, structured benchmark JSON, raw prompt responses and a summary. This is a pipeline smoke test, **not** the complete 50-question quality tournament and not a model-quality score. The full tournament requires evaluator calibration and human scoring before rankings are published.

See [CPU smoke protocol](docs/CPU_SMOKE_BENCHMARK.md) for the exact run contract and limitations.

## Repository status

The repository contains benchmark specifications, candidate matrices and validation scaffolding. These are preparation artifacts, not proof that models have been benchmarked, a web app has been deployed or training has begun. Check workflow runs and linked artifacts for verified progress.
