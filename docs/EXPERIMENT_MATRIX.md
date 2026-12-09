# Experiment matrix and protocol

## Staged design

### A. Engine microbenchmark (same model artifact)

| Engine | Role | Admission |
|---|---|---|
| llama.cpp / llama-server | GGUF baseline | Native CPU build, record commit and flags |
| RoninCPU | Experimental in-house SIMD kernel path | Q4_0 microkernel only; not yet a full runtime; compare only kernel-level until R1/R2 gates pass |
| ik_llama.cpp | CPU-focused GGUF fork | Same GGUF; record supported quant |
| mistral.rs | Rust runtime | Verify exact architecture and CPU quant support |
| llama-rs | Rust GGUF/ONNX runtime | Verify architecture, tokenizer and server parity |
| Candle | Rust ML framework | Exploratory; equivalent model implementation only |
| OpenVINO GenAI | Optimized runtime | Exact model/export must be supported on CPU |

Use one dense control model supported by all admitted engines. Keep engine comparisons separate from model comparisons. The RoninCPU kernel lab is not an admitted end-to-end engine until it can load a model and match reference logits.

### B. Model tournament

Current compact lane: Qwen3.5 4B, Granite 4.2 3B and LFM2 2.6B, all Q4_K_M. LFM2 is a hybrid convolution/attention architecture and must be reported as a separate subgroup, not treated as an apples-to-apples dense Transformer. Ministral 3 3B is catalogued but disabled pending a pinned GGUF revision and verified file. Next tiers: 7B–15B and 20B–30B quantized models, plus MoE/hybrid architectures only after compatibility verification. For each model record exact repository, immutable revision, file name, SHA-256, license, tokenizer/chat template, architecture, total/active parameters, quantization, file size and support evidence.

### C. Text holdout

Use benchmarks/text-holdout-50.jsonl. Reference answers and rubrics are evaluator-only and must never be sent to a model. Same system instruction, prompt, max tokens, stop conditions, temperature 0 where supported, fixed seed where supported, no tools/RAG/browsing. Preserve raw output.

Score with exact checks where possible and 0–4 rubrics for reasoning, correctness, completeness and instruction following. Blind pairwise review by at least two people for subjective tasks. Report category means, total mean, pass rate, severe errors and inter-rater agreement. LLM-as-judge is secondary only.

### D. Image tournament

Use benchmarks/image-holdout-24.jsonl with fixed prompt, seed and dimensions. Run:
- Capability track: model-recommended resolution, sampler and steps; report actual settings.
- Controlled track: 512x512 and fixed seed; only compare common steps/guidance when technically meaningful.

Candidate families: Sana 0.6B/1.6B; FLUX.2 Klein 4B; Z-Image-Turbo; Stable Diffusion 3.5 Medium/Turbo; supported OpenVINO exports. Verify exact model card, license and CPU path before enabling.

CPU-only image generation may be very slow. First run a 256px/low-step smoke and one 512px sample. OOM/timeouts remain in results; never silently reduce resolution or steps.

Image quality:
- Automated: CLIP text-image similarity, aesthetic score, ImageReward/PickScore where compatible, image validity, latency, peak RSS.
- Human blind ratings 1–5: prompt adherence, composition, anatomy/geometry, detail/materials, style consistency, artifact severity.
- Keep raw images and per-prompt metrics. Automated metrics are not a substitute for human review.

### E. Repeatability and decision

At least 3 measured repetitions for speed; report median and p90. Separate warmup, download, load, prefill, decode and generation. Repeat winner on another runner if possible. Publish a Pareto frontier: quality vs latency vs memory.

## CPU matrix

| Dimension | Values |
|---|---|
| Threads | 1, 2, 4 |
| Affinity | default, pinned if supported |
| Weight quant | Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, IQ3_S, Q2_K |
| KV cache | f16, q8_0, q4_0 where supported |
| Context | 2K, 4K, 8K; 16K only if memory allows |
| Batch/ubatch | default plus small documented sweep |
| mmap | on/off only if supported and useful |
| Build | Release + native CPU flags; portable build separately |

Start with 4 threads and compare 2. Do not assume previous thread tuning transfers between CPUs or engines.

## Metrics

LLM: load_seconds, prefill_tokens_per_second, decode_tokens_per_second, time_to_first_token_ms, total_generation_seconds, peak_rss_mb, model_file_bytes, kv_cache_type, context_tokens, quality_total, quality_by_category, pass_rate, severe_errors.

Image: load_seconds, generation_seconds, peak_rss_mb, clip_score, aesthetic_score, image_reward, human_scores, width, height, seed, image_sha256.

Common: run_id, timestamp_utc, commit_sha, runner_os, cpu_model, cpu_flags, logical_cpus, ram_mb, engine, engine_version, model_id, model_revision, quantization, status, error.

## Admission gates

G0 compatibility: model loads and produces valid output.
G1 resources: peak RSS below conservative 14.5 GB on a 16 GB runner.
G2 stability: no crashes across 3 repetitions.
G3 speed: record actual throughput; no fabricated universal threshold.
G4 quality: no promotion without holdout score and raw outputs.
G5 reproducibility: pin model and engine revisions.

## References
- https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench
- https://github.com/EricLBuehler/mistral.rs/tree/master/releases
- https://docs.rs/crate/llama-rs
- https://github.com/huggingface/candle
- https://github.com/NVlabs/Sana
- https://docs.openvino.ai/nightly/about-openvino/release-notes-openvino.html


## Holdout privacy
This repository is public. The current text prompts, references and rubrics are therefore visible; the set is reproducible but not a sealed blind test. For strict blind evaluation, store prompts and answer keys in a private repository or supply them from private Actions secrets. Never pass references/rubrics to the candidate model.


## Web research tournament

Use `benchmarks/web-research-holdout-30.jsonl` and `configs/web-research.yaml`. This is a separate capability lane: candidates must autonomously select tools, search with freshness constraints, open pages, extract evidence, cross-check claims and produce claim-level citations. A model that answers from parametric memory without using web tools does not pass.

Score each task on correctness (30%), source quality (20%), citation precision (20%), freshness (10%), coverage/conflict handling (10%) and tool use/recovery (10%). Report the dimensions separately as well as the weighted total. Record provider, query count, opened-page count, extraction failures, source dates, citations, end-to-end latency and model tokens/s. Keep a fixed-query retrieval baseline to distinguish search-provider quality from the model's tool-selection/reasoning ability.

See `docs/WEB_RESEARCH_ARCHITECTURE.md` for tool contracts, provider fallbacks, research loop, citation provenance, SSRF/prompt-injection defenses and acceptance criteria.
