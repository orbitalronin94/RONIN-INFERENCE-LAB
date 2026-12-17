# Ronin Engine v1 — native CPU runtime

This branch starts the long-term Ronin-owned inference engine as an isolated Rust implementation. It does **not** replace the pinned llama.cpp control or claim end-to-end performance yet.

## Design contract

- Target first: x86-64 CPU, Qwen3.5-4B Q4_K_M.
- llama.cpp remains the external correctness/performance oracle until Ronin can load, tokenize, prefill and decode the same model independently.
- Keep proven work: bounded GGUF parsing, read-only mmap tensor views, direct-from-mmap preparation, Q4_K full-row GEMV, fused full-K accumulation and the multi-row 16/64-row experiments.
- Revalidate each optimization in the Rust engine. A C++ microbenchmark win is a candidate, not an automatic Rust speedup.
- Keep scalar reference, AVX2/FMA and any future ISA paths separate; runtime dispatch must never execute unsupported instructions.
- Every fast path has a scalar/reference fallback and differential tests.
- Measure cold preparation, steady-state decode, prefill, TTFT, wall time and peak RSS. No kernel-only result is described as model throughput.
- Acceptance target: at least 1.10x llama.cpp end-to-end generation throughput on the pinned full model, with identical runner, model bytes, tokenizer, prompts, thread settings and sampling; no quality regression on the fixed holdout. Smaller repeatable gains are useful engineering progress, but do not pass the user's 10% acceptance gate.

## What is and is not carried forward

**Candidates to port and remeasure**
1. Read-only mmap + zero-copy GGUF tensor views.
2. Direct mmap-to-prepared-row layout (avoid materialize-then-pack).
3. Full-row Q4_K × Q8_K GEMV with accumulators retained across the complete K dimension.
4. Multi-row/shared-activation paths for 16 and 64 rows, selected only for shapes where they win.
5. Runtime CPU-feature dispatch and the independent GGML arithmetic oracle.

**Not promoted**
- Prepared-metadata sidecar patch: current upstream integration diverged from reference outputs and regressed full-model prefill/decode.
- AVX-512 VNNI Q4_K candidate: slower than upstream in measured comparisons.
- T05 frame-pointer flag and H28 direct-store change: not repeatable net full-model wins.
- Prefetch and other hypotheses remain experiments until measured.

## Implementation milestones

### E0 — Rust core and format contracts
Create a dependency-light crate, establish exact GGUF quantized block layouts, compile/test in CI. No unsafe SIMD yet.

### E1 — GGUF reader and mmap — implemented, real model validated
Ported bounded GGUF v2/v3 metadata and tensor descriptor parsing, read-only POSIX mmap ownership and borrowed zero-copy tensor byte views. Validates file bounds, alignment, dimensions, tensor byte sizes, duplicate keys/names and overlapping ranges. The parser never casts arbitrary mapped bytes to typed structs. Pinned Qwen3.5-4B Q4_K_M audit passed: 3,032,091,584-byte file, 426 tensors, 44 metadata entries, 97 Q4_K tensors and 1,631,600,640 Q4_K payload bytes.

### E2 — scalar quantized kernels — implemented, real weights validated
Added binary16-to-f32 conversion, Q4_K scale/min unpacking, GGML-compatible Q8_K activation quantization and scalar Q4_K × Q8_K dot product. A separate bitfield reconstruction and expanded-nibble reference checks 10,000 deterministic randomized blocks. A separately structured Rust reference port of the pinned GGML generic accumulation order was used for 1,164 sampled real blocks: maximum absolute error 7.152557373e-7. A full 2D GEMV over the real `token_embd.weight` tensor (K=2,560, N=248,320) also passed, with maximum absolute output error 2.086162567e-7. This reference is a source-derived Rust port, not yet a direct call into the compiled GGML library; C-library differential and speed measurements remain next. These checks are operator validation, not full-model logits or throughput.

### E3 — scalar Q4_K GEMV — first implementation in place
Added a row-major 2D Q4_K matrix-vector operator over mmap-backed tensor bytes. It quantizes the input into Q8_K blocks once and reuses them across output rows. It passed a complete projection over the real `token_embd.weight` tensor (248,320 output rows) against a separate Rust port of the pinned GGML generic algorithm. Next: link the actual pinned GGML C implementation into the same-runner harness and measure both paths before adding prepared layouts or SIMD.

### E3b — Q8_0 projection primitive — implemented, compiled-GGML differential PASS

The pinned Qwen3.5 GGUF inventory contains 152 tensors of GGML type 8 (Q8_0), alongside 97 Q4_K tensors and 177 F32 tensors. Added the canonical 34-byte Q8_0 block layout, GGML-compatible positive-scale `amax/127` activation quantizer with `roundf` semantics, integer-dot block operator and row-major Q8_0 GEMV. Unit tests cover layout, zero blocks, quantization bounds, dequantized-dot agreement, multi-row GEMV and shape rejection. Direct differential validation against the pinned compiled GGML Q8_0 reference now passes: 4,096 deterministic blocks, zero quantizer byte mismatches, zero dot mismatches and maximum absolute dot error 0. The test validates the canonical block/quantizer/dot contract; Q8_0 GEMV performance and integration into a complete model graph remain unmeasured.

### E4 — AVX2/FMA and multi-row kernels
Add SIMD only after scalar parity. Test 1/4/16/64 rows and multiple working sets. Select by measured shape/CPU dispatch, retaining fallback.

The exact hybrid layer schedule and operator shapes are recorded in [QWEN35_EXECUTION_MAP.md](../docs/QWEN35_EXECUTION_MAP.md): 24 Gated DeltaNet layers and 8 full-attention layers in a 3:1 repeating pattern. This is a pinned-source/configuration map, not an implemented model graph.

### E5 — first executable model slice
Load GGUF, embed/tokenize using verified tokenizer metadata, execute one complete projection/normalization path, then progressively add Qwen3.5 blocks. Compare intermediate tensors/logits with llama.cpp.

### E6 — full Qwen3.5-4B inference
Implement the exact Qwen3.5 architecture from the pinned GGUF metadata and upstream graph: tokenizer/chat template, embeddings, every attention and recurrent/DeltaNet path, normalization, RoPE, KV/recurrent state, output head and greedy decode. Validate intermediate tensors and logits against pinned llama.cpp before timing. Then run the fixed 50-prompt holdout.

### E7 — optimization tournament
Accumulate only individually validated compatible improvements, then benchmark the combined engine against pinned llama.cpp on identical hosts and inputs.

## First acceptance gate

Current Rust core CI passes formatting, tests and Clippy. The parser has passed against the pinned real Qwen3.5-4B file, and 1,164 real Q4_K blocks pass differential comparison with the pinned GGML generic implementation. The scalar GEMV is implemented, unit-tested and has passed a full real 2D model-tensor comparison against the source-derived GGML-order reference. A direct compiled-GGML comparison now passes on the real Qwen3.5 token-embedding row: GGML optimized and generic both returned 0.191643894, while Ronin returned 0.191643775 (absolute error 1.19e-7). The first 21-pair same-runner kernel-only benchmark measured 290.984 ns for pinned GGML generic and 862.095 ns for the initial Ronin FFI path (0.337531x; Ronin is 2.96x slower). This is an honest scalar baseline, not a win. The next experiment removes per-block temporary-array reconstruction from the FFI hot path and remeasures with the same model row, activation, runner, and alternating 21-pair protocol. The decisive full-model paired A/B against llama.cpp remains blocked: this branch currently has no tokenizer, transformer/model graph, attention or recurrent-state implementation, output head, sampler or generation CLI. No full-model speedup is claimed. The required acceptance target is >=1.10x llama.cpp end-to-end throughput with parity on the fixed holdout.


### E4 — AVX2 block kernel: compiled-GGML paired result (2026-12-17)

The AVX2 Q4_K block path now processes packed groups with integer SIMD accumulators and avoids repeated per-group horizontal reductions. The scalar path remains the reference/fallback. Rust CI passed 12 tests and Clippy with warnings denied; the randomized AVX2-vs-scalar test covered 4,096 blocks.

On the pinned real Qwen3.5-4B Q4_K_M token-embedding row (K=2,560; 10 Q4_K blocks), the same-runner alternating kernel harness ran 21 paired repetitions, 2,000 iterations per arm/repetition. Medians: Ronin AVX2 **113.095 ns**, pinned GGML generic **293.555 ns**, pinned GGML optimized dispatch **65.656 ns**. Ronin is **2.596× faster than the generic diagnostic**, but only **0.581× the optimized GGML dispatch speed** (about 1.72× slower). Absolute output error was **8.94069672e-8** and parity passed.

This is a real-weight, kernel-only diagnostic—not a model-layer or full-model throughput result. The generic GGML function is not the production optimized dispatch. Therefore this result does **not** establish a win over llama.cpp and does not pass the full-model acceptance gate. The AVX2 implementation is retained as a validated candidate and fallback experiment while optimization continues. Evidence: [real-model paired audit run 50026638987](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50026638987) and [Rust CI run 50026639103](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50026639103).


### Qwen3.5 execution contract

The pinned upstream hybrid graph and tensor/state bring-up contract are documented in [`docs/QWEN35_EXECUTION_MAP.md`](docs/QWEN35_EXECUTION_MAP.md). This is a source audit, not an implemented model path. The exact recurrent-layer mask and GGUF tensor inventory must be extracted from the pinned file before graph execution is written.


### E4 recheck — Q4_K AVX2 on latest pinned audit (2026-12-17)

The latest real-model audit on the current branch revalidated GGUF v3 parsing (44 metadata entries, 426 tensors; type counts: 177 F32, 152 Q8_0, 97 Q4_K) and Q4_K differential checks. The alternating real-row kernel run measured Ronin **123.188 ns**, GGML generic **245.069 ns**, and optimized GGML dispatch **68.131 ns**. Ronin is **1.989× faster than the generic diagnostic**, but only **0.553× the optimized dispatch** (about 1.81× slower). Absolute output error was **8.94e-8**, parity PASS. This is kernel-only; no full-model result. [Latest audit run 50028554193](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50028554193).


### E3c — Q8_0 direct oracle and Q4_K recheck (2026-12-17)

The real-model audit now compiles and calls the pinned GGML generic Q8_0 quantizer and Q8_0×Q8_0 dot oracle. Run [50030294637](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50030294637) passed the full audit, including 4,096 Q8_0 blocks with **0 quantization mismatches, 0 dot mismatches and 0 maximum absolute dot error**. This supersedes the earlier failing diagnostic run; no Q8_0 performance claim is made.

The same run rechecked the real Q4_K token-embedding row with 21 alternating paired repetitions and 2,000 iterations per arm: Ronin **169.571 ns**, pinned GGML generic **354.934 ns**, optimized GGML dispatch **83.787 ns**. Ronin reached **2.093×** the generic diagnostic speed but only **0.494×** optimized dispatch speed (about 2.02× slower). Absolute output error was **8.94069672e-8**, parity PASS. The run is a kernel-only measurement; it is not model throughput and does not approach the required full-model ≥1.10× acceptance gate.


### E3d — latest compiled-GGML audit (2026-12-17)

Run [50039503898](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50039503898) completed successfully on the pinned Qwen3.5-4B file and pinned llama.cpp commit. The direct Q8_0 oracle now reports **4,096 blocks, 0 quantization mismatches, 0 scale mismatches, 0 quantized-value mismatches, 0 dot mismatches, and 0 maximum absolute dot error**. This confirms exact block/quantizer/dot parity for the deterministic corpus; it does not establish projection or model-level performance.

The same run repeated the real Q4_K token-embedding row benchmark (K=2,560; 10 blocks; 21 alternating pairs; 2,000 iterations per arm): Ronin **85.338 ns**, pinned GGML generic **187.940 ns**, optimized GGML dispatch **47.866 ns**. Ronin is **2.202× faster than the generic diagnostic**, but only **0.561× the optimized dispatch** (about 1.78× slower). Absolute output error is **8.94069672e-8**, parity PASS. This is still a kernel-only measurement, not full-model throughput. The optimized dispatch remains faster than Ronin.

The Rust core CI for the same commit also passed: [run 50039504057](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50039504057). The audit evidence artifact is available from the [workflow run](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50039503898). Full Qwen3.5 execution, intermediate-tensor/logit parity, and same-runner full-model A/B remain outstanding; the acceptance gate remains at least **1.10×** llama.cpp end-to-end throughput with quality parity on the fixed holdout.


### E3e — tokenizer metadata contract and scalar transformer operators (2026-12-17)

The GGUF tokenizer metadata is now parsed as a strict contract rather than inferred: GPT-2 BPE model, Qwen3.5 pre-tokenizer identifier, 248,320 vocabulary entries, 247,587 merges, EOS 248046, padding 248044, no implicit BOS/EOS insertion, and the exact embedded 7,756-byte chat template. The real-file audit validates these values. This is metadata extraction only; the Qwen3.5 pre-tokenizer, BPE encoder/decoder and template renderer are not yet implemented.

Added scalar f32 correctness baselines for RMSNorm, SiLU/SwiGLU and residual addition. RMSNorm preserves the pinned GGML CPU accumulation sequence (f64 accumulation of f32 products, f32 mean/scale, then multiply by weight); a hidden-size-2560 test checks exact equality against that source-derived sequence. These are unit-tested primitives, not yet differentially executed as a GGML graph and not yet integrated into a model layer. The next correctness gate is a compiled-GGML graph-level comparison for these operators, followed by the first complete recurrent-layer slice.

Latest real-model audit [50042247375](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50042247375) passed, including Q8_0 direct oracle (4,096 blocks; zero scale, value, quantizer and dot mismatches; max absolute dot error 0). Its Q4_K real-row kernel medians were Ronin **147.979 ns**, pinned GGML generic **381.052 ns**, and optimized GGML dispatch **84.480 ns**. Ronin is **2.575×** faster than the generic diagnostic but only **0.571×** optimized dispatch speed (about 1.75× slower). Output error was **8.94e-8**, parity PASS. This is kernel-only; no full-model result.

The exact pinned GGUF and upstream revisions remain unchanged. Full tokenizer execution, 32-layer hybrid graph, recurrent state/KV cache, intermediate-tensor/logit parity, generation CLI and same-runner full-model A/B remain outstanding. The acceptance gate remains at least **1.10×** llama.cpp end-to-end throughput with quality parity on the fixed holdout.


### E4f — compiled-GGML operator audit and first full-projection timing (2026-12-17)

The compiled-GGML audit [run 50143853616](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50143853616) completed successfully against the pinned Qwen3.5-4B Q4_K_M weights and llama.cpp commit. The Rust core CI [run 50143853769](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50143853769) also passed.

A complete Q4_K matrix-vector projection over the real token-embedding tensor (K=2,560, N=248,320) matched compiled GGML within **4.76837158e-7 maximum absolute error**. In the nine-repetition alternating timing harness (two iterations per arm per repetition), median projection times were **26.7318565 ms for GGML** and **26.2225965 ms for Ronin**, or **1.019421×** (about **1.9% faster**). This is a preliminary single-run operator result, not a 10% win, not a transformer layer, and not end-to-end inference. It needs independent repetition before being treated as a stable performance improvement.

The separate real-row Q4_K kernel-only check measured **89.036 ns Ronin vs 87.147 ns optimized GGML dispatch** (**0.978789×**), with **1.1920929e-7** absolute output error and parity PASS. The generic GGML diagnostic was 354.161 ns; comparing against that generic path would materially overstate the production result.

The Q8_0 row-dot SIMD diagnostic measured **243.310 ns Ronin vs 107.141 ns optimized GGML dispatch** (**0.440345×**), despite exact quantizer and dot parity across 4,096 deterministic blocks. Q8_0 SIMD is therefore a performance regression candidate, not an optimization win; it must be improved or bypassed before it is promoted into model execution.

The same audit passed the scalar transformer-operator graph differential, single-token and grouped multi-token Gated DeltaNet differentials, and streaming multi-token SSM convolution differential. These establish operator-level numerical contracts only. The tokenizer implementation, complete hybrid Qwen3.5 graph, full-attention layers, KV/recurrent cache integration, output head, sampler, generation CLI and 50-prompt full-model paired A/B are still outstanding. **Measured full-model speedup remains 0%; the ≥1.10× acceptance gate is not met.**


### E4g — repeat paired audit: preliminary projection gain did not reproduce (2026-12-17)

The next same-runner audit [run 50147150378](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50147150378) repeated the exact pinned model and GGML comparison. Numerical checks passed, but the prior **1.019421×** Q4_K full-projection result did **not** reproduce:

- Full real Q4_K projection (K=2,560, N=248,320): GGML **43.5464985 ms**, Ronin **47.4569245 ms**, **0.917601×** (Ronin about 8.2% slower); maximum absolute output error **4.76837158e-7**, parity PASS.
- Real Q4_K row kernel: GGML optimized dispatch **69.763 ns**, Ronin **75.338 ns**, **0.925987×**; output error **1.1920929e-7**, parity PASS.
- Q8_0 row kernel after the F16C AVX2 rewrite: GGML dispatch **82.276 ns**, Ronin **142.039 ns**, **0.579249×**; exact row output and 4,096-block quantizer/dot differential, parity PASS. This improved on the previous 0.440345× measurement but remains substantially slower than GGML.

The run also passed grouped multi-token Gated DeltaNet (output max error **1.49011612e-8**, state max error **2.23517418e-8**) and streaming SSM convolution (window, sequence and final-state errors all **0**). This is valuable numerical coverage, not throughput.

**Conclusion:** the single 1.9% full-projection advantage was noise/host variation and is not accepted as a repeatable gain. The current measured Q4_K projection is slower than GGML; Q8_0 is also slower. Full-model speedup remains unmeasured (acceptance gate not met). Next optimization work must target the actual Q4_K row/GEMV bottleneck and eliminate or replace the slower Q8_0 path before adding them to the model graph.


### E4h — higher-variance projection result and stronger repeat protocol (2026-12-17)

The follow-up real-model audit [run 50147810555](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50147810555) and Rust CI [run 50147810572](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50147810572) both passed. On the same 4-vCPU AMD-family runner (AVX2/FMA/F16C; no AVX-512), the real Q4_K token-embedding row measured **89.728 ns Ronin vs 87.394 ns GGML optimized dispatch** (**0.973982×**, still 2.6% slower). The full real projection (K=2,560, N=248,320) measured **26.435524 ms Ronin vs 27.482840 ms GGML**, or **1.039618×** (3.96% faster), with maximum absolute error **4.76837158e-7** and parity PASS. Q8_0 row-dot remained slower at **0.579632×**.

This is the second observed positive full-projection result, but it does not yet establish a stable win: the immediately preceding repeat was **0.917601×**, and the row kernel itself remains slightly slower than optimized GGML. The timing harness previously averaged only two projection calls per sample. It has now been strengthened to **15 alternating paired repetitions × 8 iterations per arm** to reduce timer noise and host jitter; the next audit must decide whether the 3.96% result reproduces. This remains one projection operator, not a transformer layer or full-model inference. **No full-model speedup is measured; the ≥1.10× acceptance gate remains unmet.**


## E8 — full-model-only validation policy (2026-12-17)

The operator-only real-model audit workflow has been retired. From this point onward, performance experiments are eligible for execution and reporting only when they run the complete pinned Qwen3.5-4B model end to end against the pinned llama.cpp baseline. Historical Q4_K/Q8_0/operator measurements above remain archival diagnostics; they are not current progress metrics and must not trigger optimization decisions by themselves.

The tokenizer module currently extracts and validates GGUF tokenizer metadata (GPT-2 model, Qwen35 pre-tokenizer, vocabulary, merges, special-token IDs and embedded template). It is **not** an executable BPE tokenizer or chat-template renderer. The native engine still cannot perform complete generation. The next implementation gate is therefore not a benchmark: implement executable Qwen35-compatible tokenization/template handling, then architecture metadata/tensor binding and the complete hybrid graph (24 recurrent DeltaNet and 8 full-attention layers), persistent decode state, output logits and greedy generation. Only after Ronin can generate independently and match llama.cpp logits on the same inputs may the 50-prompt paired full-model A/B run be enabled.

No new kernel/operator benchmark is an acceptable substitute. Full-model acceptance remains: same pinned model bytes, tokenizer/template, prompts, runner, threads and decode settings; logits/quality parity; reproducible throughput of at least 1.10x pinned llama.cpp. Until that exists, measured full-model speedup remains 0% / unmeasured.


### E9 — GGML token attributes and byte-level decoding (2026-12-17)

The executable Qwen35 tokenizer now reads `tokenizer.ggml.token_type` from the GGUF and requires one attribute per vocabulary entry. Special-token splitting follows GGML token attributes (UNKNOWN, CONTROL and USER_DEFINED) rather than guessing from strings that merely look like `<|...|>`. This prevents ordinary vocabulary text from being silently reclassified as control tokens. The parser rejects missing, malformed or length-mismatched token-type metadata.

Added strict byte-level decoding for merged GPT-2 BPE pieces, UTF-8 reconstruction, optional special-token preservation/skipping, and out-of-vocabulary rejection. Synthetic tests cover merged ASCII, multibyte UTF-8, special-token handling, normal control-looking text, out-of-range IDs and mixed Spanish/English/CJK round-trips with whitespace. Rust CI passed **43 tests plus Clippy** on commit `74a2df1`; the dependency lockfile is committed and tests/Clippy run with `--locked`. A subsequent guard makes pre-tokenization fail closed if the regex leaves any byte uncovered; its expanded test suite is being checked in CI.

This is still not tokenizer parity evidence: the executable tokenizer has not yet been compared against the pinned llama.cpp tokenizer on a diverse fixed corpus, and the exact GGUF chat template still has no renderer. No inference graph or full-model benchmark is enabled by this change.


### E10 — Qwen3.5 text chat-template renderer and tokenizer parity hardening (2026-12-17)

Added a deliberately bounded text-only renderer for the embedded Qwen3.5 template. It handles the exact system/user/assistant message framing, the most recent user-query boundary, assistant reasoning extraction and the `enable_thinking` generation suffix. The renderer refuses GGUF templates missing the audited Qwen3.5 structural markers; it is not a general Jinja interpreter and does not implement tool calls, tool responses, image or video payloads.

The tokenizer now exposes llama.cpp-compatible special-token partition modes: USER_DEFINED tokens are split regardless of `parse_special`, while CONTROL and UNKNOWN tokens are split only when `parse_special=true`. Decode also handles GGML BYTE token entries (`<0xNN>`) as raw bytes instead of incorrectly treating them as GPT-2 byte-alphabet text. The Qwen3.5 pre-tokenizer regex was checked against the exact expression in pinned llama.cpp commit `756aea708a097e27c1aa437c4f1a2059c592ab8a`; it matches the upstream expression byte-for-byte.

Added a fixed 12-case multilingual corpus (Spanish, English, CJK, combining marks, emoji, contractions, whitespace/newlines, digits and embedded special tokens), plus a C++ oracle harness calling the pinned llama.cpp `llama_tokenize` API with `add_special=false, parse_special=true`. A dedicated correctness-only workflow loads the real pinned Qwen3.5 GGUF in vocab-only mode and diffs exact token IDs against the pinned llama.cpp C API. The final run **50162181540** passed all 12 fixed multilingual cases with exact ID parity. This is a functional parity check, not a speed test.

The real-GGUF smoke binary now also renders a system/user prompt, encodes it with special-token parsing enabled, and verifies an exact encode/decode round trip. Full text-only prompt-render parity against llama.cpp remains to be established, as does full model graph and generation.


### E11 — metadata-driven Qwen3.5 config and exact tensor manifest (2026-12-17)

Added a validated `Qwen35Config` extracted from the real GGUF: hybrid layer mask, hidden/FFN sizes, full-attention head counts, RoPE/MRoPE sections, SSM dimensions, and vocabulary size. Validation checks positive dimensions, the 3:1 recurrent/full-attention schedule shape, divisibility constraints and the paired MRoPE section total.

Added an exact tensor manifest derived from that config and the GGUF's key/value head dimensions. It checks every tensor name, GGUF dimension order and quantization type across the 32 layers plus global tensors. The pinned Qwen3.5-4B file must match **426/426 descriptors**: 24 recurrent layers with 14 tensors each, 8 full-attention layers with 11 each, and 2 global tensors. It rejects missing, extra, duplicate, wrong-shape and wrong-type tensors. Synthetic tests cover those failure modes; Rust CI passed 59 tests before the last zero-copy integration and the follow-up Clippy correction.

### E12 — zero-copy named tensor store

Added `Qwen35TensorStore`, which binds validated tensor names to the existing read-only mmap and returns borrowed byte slices with dimensions and GGML type metadata. It does not copy payloads, cast raw bytes into typed structures, or silently resolve unknown names. The real-GGUF smoke audit now opens the token embedding, a recurrent QKV projection and a full-attention Q projection through this store and asserts that all 426 names are addressable. This establishes tensor discovery and byte-view binding, not tensor decoding, graph execution or logits.

The correctness-only real-model workflow now also asserts the full tensor inventory and zero-copy store checks. The fixed 12-case tokenizer-ID diff against pinned llama.cpp has passed with exact token-ID parity. The renderer is still a bounded text-only implementation; no full model inference or full-model speedup is claimed.


### E13 — real Qwen3.5 tokenizer differential PASS (2026-12-17)

The correctness-only workflow [run 50162181540](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50162181540) completed successfully against the pinned Qwen3.5-4B GGUF and pinned llama.cpp commit. The real model's embedded tokenizer metadata loaded successfully; the 426-tensor manifest and mmap-backed tensor store smoke checks passed; the text-only chat prompt rendered and round-tripped through the tokenizer.

Most importantly, Ronin and llama.cpp emitted **identical token IDs for all 12 fixed multilingual corpus cases** with `add_special=false, parse_special=true`. Coverage includes English, Spanish, accented/combining Unicode, CJK, emoji, contractions, digit runs, whitespace/tabs/newlines and embedded control tokens. The workflow uploaded artifact `ronin-qwen35-tokenizer-parity-50162181540` with both ID lists and smoke evidence.

This closes the tokenizer-ID parity gate for the tested corpus, not all possible strings. The chat-template renderer remains a strict text-only subset and has not yet been differentially evaluated against the embedded Jinja template. No transformer layer graph, full prefill/decode, logits parity, generation CLI or full-model speedup is claimed.


### E14 — Q4_K token embedding lookup and tied output head (2026-12-17)

Added row-wise Q4_K dequantization for the token embedding matrix, including block/row bounds and byte-length validation. The Qwen3.5 runtime can now fetch a token embedding by ID from the real token_embd.weight tensor. Added final RMSNorm, tied Q4_K vocabulary projection (the pinned GGUF has no separate output.weight), and deterministic greedy selection with non-finite-logit rejection.

The scalar Q4_K row-dequantization tests cover group ordering and malformed requests; the output sampler tests cover deterministic ties and invalid logits. Rust CI passed format, tests and Clippy on commit aed9ce9. The real-model smoke workflow now exercises one actual token row, a complete 248,320-logit tied output projection and greedy selection. Those are functional checks only, not a complete generation path or a speed claim.

A real-weight differential harness is being added around the pinned llama.cpp API: it captures the layer-0 input and layer-1 input for one token, then compares Ronin's complete recurrent block against the upstream model. The same capture also provides an oracle for token embedding row dequantization. The parity thresholds are correctness gates; no full-model throughput result exists yet.


### E15 — First-position full-model forward path (2026-12-17)

Implemented the Qwen3.5 full-attention block for position zero, including the joint per-head Q/G projection, Q/K RMSNorm, one-token causal attention, sigmoid output gate, output projection, residual, post-attention norm and SwiGLU FFN. At position zero MRoPE contributes no rotation; later positions, nontrivial MRoPE and KV-cache reads across prior tokens remain deliberately unsupported.

Added the first-token model orchestrator: token embedding → all 32 hybrid blocks (24 recurrent + 8 full-attention) → final RMSNorm → tied vocabulary projection → greedy token. The pinned llama.cpp oracle now captures the same first token's full logits as well as layer activations, and a differential runner checks the full 248,320-logit vector and greedy token. The full-model comparison is running in GitHub Actions; no parity result is claimed until it passes. Rust CI passes **72 tests**, including a regression test for the per-head interleaved Q/G layout.

This is a full 32-layer forward pass for a single token at position zero, not yet multi-token prefill or autoregressive generation. No throughput benchmark has been run and there is still no measured speedup over llama.cpp.


### E16 — First full-model logits comparison: mismatch isolated for diagnosis (2026-12-17)

The first 32-layer, first-token comparison against pinned llama.cpp ran end to end, but **did not pass logits parity**. For token ID 9419, Ronin and llama.cpp selected the same greedy token (11), yet the 248,320 logits differed by max absolute error 5.215054750e-1 and RMSE 9.350512665e-2. This is not an accepted model-parity result and is not a performance result.

The same run confirmed exact token-embedding row parity (max abs 0), and recurrent layer 0 parity (max abs 5.960464478e-8; RMSE 1.136746030e-8). The likely remaining discrepancy is downstream of that block. A new correctness-only oracle now captures the first full-attention layer's input/output boundary and runs an isolated layer-3 differential before repeating the complete first-token comparison. The first-position full-model path remains experimental until those checks pass.


### E17 — Per-layer full-graph differential harness (2026-12-17)

The next real-weight oracle run narrowed the first-position attention implementation: the isolated layer-3 full-attention block now matches pinned llama.cpp to max absolute error **2.384185791e-7** and RMSE **1.613175205e-8**. The recurrent layer-0 comparison also remains within floating-point noise. However, the complete 32-layer logits comparison still fails (max absolute error **4.256386757e-1**, RMSE **8.313824812e-2**) despite selecting the same greedy token (11). Therefore the full-model graph is **not yet numerically validated**.

To avoid guessing which later block drifts, the oracle now captures the input vector to every one of the 32 transformer blocks in a single llama.cpp decode. A single-load Rust differential runner executes each corresponding Ronin block from a fresh zero state and compares its output with the next captured upstream block input. This should identify the earliest divergent recurrent or full-attention layer without repeated model downloads or repeated llama.cpp builds. The audit is correctness-only; no kernel/operator speed tests or performance claims are being made. Multi-token generation and the ≥1.10× full-model speed target remain outstanding.
