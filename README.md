# RONIN INFERENCE LAB

Reproducible CPU-first benchmark suite for open-weight language and image models.

**Target:** GitHub-hosted Ubuntu runner, nominally 4 vCPU / 16 GB RAM, CPU-only. Record actual hardware on every run; hosted runner specifications can change.

## Goals
1. Compare inference engines independently from model quality.
2. Compare models and quantizations under a fixed resource budget.
3. Evaluate text quality on a 50-question Spanish holdout.
4. Evaluate image quality on a 24-prompt fixed-seed holdout.
5. Evaluate live web-research ability on a 30-task benchmark: search, extraction, citations, freshness, cross-checking and safe tool use.
6. Produce machine-readable results and a reproducible leaderboard.
7. Never label an unexecuted configuration as benchmarked.

## Lanes
- LLM: llama.cpp, ik_llama.cpp, mistral.rs, llama-rs; Candle exploratory; OpenVINO GenAI conditional on exact model support.
- Image: Diffusers/PyTorch CPU baseline; OpenVINO/Optimum Intel where the exact checkpoint is supported.
- Candidate image families: Sana, FLUX.2 Klein, Z-Image-Turbo, Stable Diffusion 3.5 variants. These are candidates, not assumed CPU-compatible.
- Web research: provider-neutral search/open/extract tools, with SearXNG/DDGS and optional Brave/Tavily/Exa/Firecrawl search adapters; static extraction plus Firecrawl/Crawl4AI browser fallback.

## Constraints
- GitHub-hosted runners are ephemeral. Cache/artifacts are for reproducible downloads and outputs, not a persistent inference server.
- 16 GB is not 16 GB available to weights: reserve headroom for runtime, tokenizer, KV cache, activations and OS.
- MoE active parameters do not equal resident weight memory.
- Keep text holdout reference answers/rubrics out of model prompts.
- Do not compare unlike quantization formats as if bit-identical.
- No network service is exposed from public runners; use Actions as batch workers and upload artifacts.

## Quick start
See docs/EXPERIMENT_MATRIX.md, docs/WEB_RESEARCH_ARCHITECTURE.md, configs/llm-matrix.yaml, configs/image-matrix.yaml, configs/web-research.yaml and benchmarks/.

## Result policy
Record commit, UTC timestamp, runner image, CPU model/flags, RAM, engine version/build flags, immutable model revision, quantization, prompt/context settings, seed, warmups/repetitions, load/prefill/decode or generation time, web provider/search/open counts and source provenance, peak RSS, exit status, output hash and quality score. Missing metrics are null, never zero. Preserve failures and OOMs.


## Holdout privacy note
This repository is public, so the current question prompts, reference answers and rubrics are visible. The text, image and web research prompts/rubrics are public reproducible evaluation sets, **not sealed blind tests**. For a genuinely hidden holdout, move prompts and answer keys to a private repository or inject them from private GitHub Actions secrets before running candidate models.
