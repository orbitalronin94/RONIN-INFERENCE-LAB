# RoninCPU — Runtime roadmap / Hoja de ruta del runtime

**Version / Versión:** 2.0 · **Status / Estado:** evidence-driven / guiado por evidencias

[English](#english) · [Castellano](#castellano)

## English

### Mission

Build a native, quantization-aware CPU inference runtime for modern language models. Start with correct low-level kernels, then add tensor operators, GGUF execution, model correctness, scheduling and end-to-end performance. llama.cpp is an external baseline and interoperability reference, not a hidden implementation dependency.

### Non-negotiable rules

- A kernel benchmark is not an inference benchmark.
- No performance claim without reproducible runs and raw evidence.
- Every optimized path needs independent reference validation.
- Compare on the same host, model hash, prompt, context, thread count and build conditions.
- Record median and p90 across at least three measured repetitions after warmup.
- Preserve failures, timeouts, OOMs and regressions.
- Dispatch only to CPU features detected at runtime.
- Track third-party code, formats and model licenses explicitly.

### Architecture and status

| Layer | Responsibility | Status |
|---|---|---|
| CPU feature detection | Safe ISA detection and dispatch | Prototype |
| Quantized kernels | Q4_0, Q4_K × Q8_K, future formats | Prototype |
| Tensor operators | GEMV/GEMM, norm, RoPE, attention, MLP | Not implemented |
| GGUF reader | Metadata, tensor descriptors, mmap views and validation fixtures | Prototype (not yet connected to model loading) |
| Execution graph | Build and schedule operators | Not implemented |
| KV cache | Allocation, layout, quantization, reuse | Not implemented |
| Runtime API | Load, tokenize, prefill, decode, cancel | Not implemented |
| Benchmark harness | Correctness, latency, throughput, memory | Partial |

### Milestones and acceptance gates

**R0 — Kernel correctness (complete)**
- Randomized scales, minima, quant values and edge cases, including zero, subnormal and maximum finite FP16 scales.
- Direct parity with canonical GGML Q4_K × Q8_K.
- Run the independent oracle and dispatch selector under ASan/UBSan; test scalar, AVX2 and VNNI selector ordering without executing unsupported instructions.
- Cache-resident, cache-thrashing and streaming measurements.
- ASan/UBSan validation passed for the independent 10,000-case oracle, dispatch selector, layout round-trip and deterministic edge fixtures (Actions run 48333454593).
- Exit: independent parity across randomized and edge cases, clean sanitizer run and stable benchmark harness.

**R1 — Multi-block/multi-row GEMV**
- Four, sixteen and sixty-four output rows, grouped through the validated four-row primitive; these are grouped calls, not separate 16/64-row kernels.
- Add a real 4096×4096 projection workload and explicit row-tile comparisons; report pack/transform cost separately from steady-state compute.
- A GGUF TensorView adapter now validates Q4_K type, 2-D [K,N] shape, 256-value block alignment, four-row alignment, canonical 144-byte blocks and exact payload byte count, then packs directly from mmap bytes into block-major storage without a source-layout vector. A real synthetic GGUF mmap → TensorView → block-major pack fixture passed the reader/oracle/sanitizer workflow (Actions 48337103078). It does not modify the source GGUF and is not yet wired into automatic model loading. Two independent three-runner 9 MiB pack A/B repeats passed with full-payload checksum equality (48339397577, 48339448498). Across the six runs, direct mmap packing took 0.386–1.899 ms median versus 6.343–10.913 ms for materialize-then-pack (about 5.0–16.6× faster), and peak RSS was consistently ~9 MiB lower. CSV artifacts are now retained correctly. This remains a synthetic loader-path result, not a full-model load claim; real Qwen3.5 GGUF tensor testing is the next experiment.
- The pinned real Qwen3.5-4B Q4_K_M tensor benchmark passed on three 4-vCPU EPYC runners (Actions 48340901696; model SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`). For the 358 MB `token_embd.weight`, direct mmap packing was 2.10–2.12× faster than materialize+pack (129–155 ms vs 274–325 ms) and reduced peak RSS by ~341 MiB. For the 13.3 MB `blk.0.ffn_down.weight`, it was 7.98–9.77× faster (1.02–1.40 ms vs 9.99–11.72 ms) and reduced peak RSS by ~12.6 MiB. Eleven samples per variant; medians/p90 and matching full-payload checksums. This measures packing only, not model load or inference throughput.
- Real Qwen3.5 `blk.0.ffn_down.weight` three-runner gate passed (Actions 48370970227; same pinned 4-vCPU host per A/B, 21 interleaved reps, 3 warmups). GGML x86 vs generic max abs 8.64e-7; Ronin full-row prepared max abs 8.34e-7. Prepared full-row AVX2 beat GGML x86 on all three CPUs: Xeon 6975P-C 0.7474→0.6567 ms (1.138×), EPYC 7763 0.9162→0.8481 ms (1.080×), EPYC 9V74 0.6874→0.5399 ms (1.273×). Median per-run speedup ratio 1.138×. The block-major four-row route remained slower. Row-major prepared-weight reorder cost 1.226–3.787 ms; extra copy 13.64 MB; total per-layer cold pack+scale+reorder 10.30–16.11 ms, implying ~109–231 repeated projections to amortize against the measured per-call savings. This is a real-weight single-layer result with synthetic Q8_K activations, not full-model tokens/s. Next gate: retain prepared row-major weights in a model cache, test more real layers, then integrate into R3 transformer execution.
- **Direct mmap full-row preparation (Actions 48371682406):** the 13.27 MB real Qwen3.5 `blk.0.ffn_down.weight` was prepared straight from the canonical row-major mmap payload into the 13.64 MB prepared layout, with no block-major intermediate and no transpose. All three 4-vCPU runners passed the architecture-independent GEMV parity/CSV gates. Full-row medians: EPYC 7763 0.8824→0.8172 ms (1.080×); EPYC 9V45 replica A 0.4762→0.4552 ms (1.046×); EPYC 9V45 replica B 0.4538→0.4330 ms (1.048×). Max absolute full-row error remains below 8.4e-7. Direct mmap preparation first-pass cost was 0.62–1.06 ms, repeated median 0.45–0.87 ms; retained prepared copy 13.64 MB. This is still one real-weight layer with synthetic Q8_K activations, not model inference.
- A bounded-scratch transpose pack was A/B-tested at tile sizes 16/64/256 on the same real tensors and three EPYC CPU SKUs (Actions 48342374123). All variants passed checksum parity but were consistently slower than direct source-major mmap packing: ~23–35% slower for the 358 MB embedding and ~74–195% slower for the 13.3 MB FFN projection. Keep direct source-major packing as default; do not promote the tiled candidate.
- Compare native GGUF row layout against any prepacked/interleaved candidate, including memory overhead and load time.
- Measure no-prefetch against 2/8/32-block prefetch across working sets and CPU families. Current evidence does not justify enabling prefetch by default; shared-activation wins are CPU/shape dependent.
- Report ns/output, effective bandwidth, checksums, median/p90 and variance. Compare with pinned llama.cpp on the same host.
- Current evidence: the synthetic 4096×4096 block-major + shared-activation path beat row-major AVX2 by 10.9–13.1% in the first matrix and 12.0–12.5% in a repeat; six runner executions covered EPYC 7763/9V74 and Xeon 6975P-C/8573C with matching checksums. Pack cost was 3.5–4.9 ms per 9 MiB matrix.
- A per-kernel selector chooses VNNI, AVX2 or scalar from runtime CPU features; this is not yet a whole-runtime dispatch layer. A validated four-row VNNI kernel now exists, but highest-ISA dispatch is not always fastest: AVX2 shared-four-row beat VNNI shared-four-row by ~13% on Xeon 6975P-C, while VNNI led by only ~1% on EPYC 9V74. EPYC 7763 has no VNNI. Keep CPU/shape-aware selection as a required follow-up; do not assume VNNI wins.
- Exact-zero Q8_K activation-block skipping passed scalar-oracle parity. At 25% zero blocks, measured gains were ~24.6–25.0% on Xeon 6975P-C and EPYC 9V74; EPYC 7763's 25% baseline was noisy. At 50%, gains were ~49.5–50.4% on all three runners. Real-model activation sparsity remains unmeasured; near-zero skipping is not enabled.
- The 11-repetition median/nearest-rank-p90 repeat passed on three runners (Actions 48336115395); a second repeat on two Xeon 6975P-C replicas and one Xeon 8573C also passed (48336579164). AVX2 four-row was ~14–19% faster than VNNI four-row on those Intel SKUs. Exact-zero skipping repeated at ~23.9–25.2% gain for 25% zero blocks and ~49.5–51.5% gain for 50% zero blocks.
- Direct packing from mapped GGUF payload bytes into block-major storage passed byte-count, round-trip and invalid-size tests under ASan/UBSan (Actions 48336608574); this helper is not yet integrated into model loading.
- **Same-host upstream kernel comparison completed** (Actions 48349660161), pinned llama.cpp commit `756aea708a097e27c1aa437c4f1a2059c592ab8a`. Three 4-vCPU runners; synthetic 4096×4096 Q4_K × Q8_K projection, 16 blocks/row, 11 repetitions; all variants passed full-output parity and shared checksum `-7200220.217`. Upstream GGML x86 measured 4.43 ns/output block on EPYC 9V45, 8.19 ns on EPYC 7763 and 7.33 ns on Xeon 6975P-C. RoninCPU AVX2 shared-four-row measured 12.77, 22.88 and 16.48 ns respectively (2.25–2.89× slower); row-major AVX2 was 14.81, 25.86 and 19.11 ns. The upstream generic reference was 21.45–69.52 ns, confirming the x86 implementation is materially optimized. Block-major pack cost was 3.34–4.55 ms and is reported separately. This is a kernel-only synthetic projection result, not a model-layer or tokens/s result. **Do not promote the current RoninCPU block-dot path as faster than llama.cpp.**
- **Prepared-scale full-row v7 merged** (PR #30, commit `31e0422`). The kernel expands Q4_K scale/min metadata once at preparation and reuses it across GEMV calls. Six independent 4-vCPU runner executions (EPYC 7763, EPYC 9V74 and Xeon 6975P-C) beat the pinned GGML x86 projection by 4.2–12.2%, with exact output parity against the generic GGML oracle. Prepared storage is +2.78%; preparation measured 3.81–5.22 ms for the 4096×4096 synthetic matrix, with a fixture-only amortization estimate of 75–188 repeated projections. v7 remains experimental: this is synthetic-weight evidence, not real-layer or full-model inference. The next gate is a real Qwen3.5-4B GGUF Q4_K projection with actual model weights, deterministic Q8_K activations, cold preparation, warm reuse, peak RSS and pinned GGML parity/performance. R1 remains open until that real-tensor gate passes.
- **First real-GGUF parity run (Actions 48367857209):** all three runners compiled successfully and verified the pinned model, but the test exposed a layout-contract bug in the benchmark harness: the mmap packer emits `[K-block][output-row]` (block-major), while the initial harness passed each row to a contiguous-`K` kernel as if it were `[output-row][K-block]`. GGML x86 matched generic (max abs error < 9e-7); Ronin v5 did not (first output -1.91448 vs -1.35075), so no timings were accepted. The harness is now corrected to consume block-major weights through four-row activation-reuse kernels; v7 has a matching prepared-metadata four-row path. The next run must pass parity before timing.
- **Real-GGUF gate implementation (PR #31):** the benchmark pins the Qwen3.5-4B Q4_K_M file by repository revision and SHA-256, reads `blk.0.ffn_down.weight` from a read-only mmap TensorView, uses the original row-major bytes for the pinned GGML reference, and directly packs the Ronin path into block-major storage before v7 scale preparation. Activations are deterministic synthetic FP32 values quantized with GGML's Q8_K routine; they are not captured model activations. The test checks GGML-x86, Ronin v5 and v7 outputs against the generic GGML oracle before timing, and records pack/preparation costs, warm GEMV latency and peak RSS. The first three-runner attempt (Actions 48366531684) verified and cached the 3.03 GB model on every runner but failed at compilation because the harness redeclared `count` in the same scope; **no timing data was produced**. The follow-up fixes that compile error and separates first/cold pack and first/cold scale preparation from repeated medians. Await the rerun before drawing any performance conclusion.
- Exit: numerical parity and a documented cache/streaming profile with no unqualified cross-CPU speedup claim; same-host upstream kernel comparison is now complete, but performance parity/win remains open.

**R2 — GGUF reader and tensor layer**
- Defensive metadata/tensor parsing; validate offsets, shapes, alignment, types and bounds, including checked dimension/byte arithmetic.
- Reject unsupported tensor types explicitly and reject overlapping in-bounds tensor payload ranges. Regression fixtures for unsupported types, overflowing dimensions and overlapping payloads pass the full validation workflow, including the GGUF reader test (Actions 48341113342).
- Avoid full weight dequantization when fused execution is possible.
- Exit: malformed-file tests and exact tensor extraction on fixtures.

**R3 — Native Qwen3.5-4B execution (direct target; no smaller-model detour)**
- The first complete model is the already-pinned `ggml-org/Qwen3.5-4B-GGUF` Q4_K_M artifact (revision `8d43d97`, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`). Text-only, batch 1, context 2,048 is the initial scope.
- This is a hybrid Qwen3.5 decoder, not a conventional dense Transformer: 32 layers with 24 Gated DeltaNet recurrent linear-attention blocks and 8 gated full-attention/GQA blocks (3:1 schedule), SwiGLU in all blocks, tied token embedding/output, partial MRoPE, and a recurrent state plus a KV cache.
- Frozen dimensions: hidden 2,560; FFN 9,216; vocabulary 248,320; full attention 16 Q / 4 KV heads, head dimension 256; rotary dimension 64; DeltaNet conv kernel 4, state/head dimension 128, 16 key groups, 32 value heads, inner width 4,096.
- First implementation step: parse and validate the actual pinned GGUF metadata and tensor inventory with `qwen35_gguf_inspect.cpp`; CI gate is `.github/workflows/test-qwen35-4b-gguf.yml`. This is a loader-contract check, not model execution.
- Implement in dependency order: mmap GGUF model/tensor registry and tokenizer → shared GEMV/GEMM, RMSNorm, activation/gating and reductions → DeltaNet convolution/recurrent state update → gated full-attention with partial MRoPE and GQA KV cache → hybrid graph/final norm/tied logits.
- Compare every operator, per-layer output, recurrent state, attention output and final logits with the pinned llama.cpp reference. Preserve scalar oracles before ISA-specific paths.
- Validate full prefill against token-by-token cached decode, sequence reset/reuse and context boundaries. Vision tower and MTP are explicitly outside the first text-inference milestone.
- Exit: real Qwen3.5-4B GGUF load, deterministic logits/greedy next-token parity on a fixed prompt set, sanitizer-clean state/cache tests, then a complete 50-prompt run.

**R4 — Runtime and scheduler**
- Stable local CLI/API, model lifecycle, bounded memory, thread policy, cancellation and diagnostics.
- Explicit tokenizer and chat-template support.
- Batch=1 latency first; batching is a separate throughput track.
- Exit: repeatable execution and robust failure handling.

**R5 — End-to-end performance**
- External baseline harness now measured: Qwen3.5 4B Q4_K_M, 50-prompt persistent llama.cpp run; see [full-model baseline](LLAMA_SERVER_FULL_HOLDOUT.md).
- Remaining gate: execute the same model/holdout on RoninCPU and compare on the same host; no RoninCPU end-to-end speedup is claimed yet.
- Same model artifact/hash and host against pinned llama.cpp.
- Report load time, prefill/decode tokens/s, TTFT, total latency and peak RSS.
- At least three measured repetitions after warmup.
- Exit: reproducible improvement on a defined workload with acceptable output parity and stability. Publish wins and losses.

**R6 — CPU-native retrieval and end-to-end RAG**
- Add a small, pinned multilingual embedding encoder and measure single-query embedding latency separately from batched throughput, including tokenization.
- Build a deterministic exact vector-search baseline (FP32 first, then SIMD-friendly INT8; explore lower-bit formats only with measured recall impact) with scalar-oracle parity and top-k selection included in timing.
- Add a pinned ANN baseline such as HNSW; report index-build/load time, resident memory, query p50/p95 and Recall@k/nDCG@10.
- Scale synthetic systems tests across 10k, 100k and 1M vectors, then validate semantic retrieval on a versioned Spanish/multilingual corpus with relevance judgements.
- Integrate retrieval, document packing, LLM prefill and decode into one CPU-only request path. Compare identical query embeddings, retrieved document IDs, prompts, model hashes and output budgets.
- Report stage timings (embedding, retrieval, optional reranking, prompt assembly, prefill/TTFT, decode), end-to-end p50/p95, peak RSS and retrieval quality. Keep cold-start/index-load separate from warm-query latency.
- Do not assume Q4_K × Q8_K accelerates vector search: vector similarity and embedding inference need their own kernels, quantization schemes and correctness/quality validation.
- Exit: reproducible end-to-end CPU RAG benchmark with pinned data/models, at least three runs, retrieval-quality metrics and a fair configured CPU baseline. Publish wins and losses; do not multiply isolated speedups into speculative RAG gains.

**R7 — Advanced CPU research**
- NUMA/affinity, prefetch, cache blocking and tensor layouts.
- KV-cache quantization with measured quality/memory trade-offs.
- Ternary kernels only for compatible ternary weights.
- Speculative decoding only after a measured draft/verify break-even.
- Exit: independently tested and benchmarked feature with comparison to previous RoninCPU and external baseline.

### Benchmark contract

Record commit and dirty state; CPU/ISA/core/RAM; OS/compiler/flags; selected dispatch path; dimensions, quantization, strides and alignment; warmups/repetitions/median/p90/variance; correctness reference/tolerance/checksums/case count; model repository/revision/file/SHA-256/tokenizer/context/prompt/thread count; load/prefill/decode/TTFT/total latency/RSS where applicable. Missing metrics are null, never zero. Failed runs remain visible.

### Current evidence

- Q4_0 AVX2: 2.53× over the project's scalar microbenchmark on AMD EPYC 7763.
- Q4_K × Q8_K: AVX2 6.62× and AVX-512 VNNI 6.89× over the project's scalar microbenchmark on Intel Xeon 6975P-C.
- VNNI is only 1.04× faster than AVX2 in that Q4_K test.
- Independent canonical GGML arithmetic parity passed on 10,000 deterministic randomized valid block pairs (Actions run 48299588931).
- The three-replica Q4_K multi-row matrix (Actions run 48304689059) covered 16 KiB, 256 KiB, 8 MiB, 64 MiB and 512 MiB working sets at 4/16/64 output rows. All 45 cases passed scalar/AVX2/shared-activation parity with matching checksums on two AMD EPYC 9V74 runners (32 MiB L3) and one Intel Xeon 6973P-C (480 MiB L3).
- The shared-activation path improved all 16- and 64-row cases on all three replicas. Speedup ranges were 1.066–1.228× for 16 rows and 1.008–1.150× for 64 rows. Four rows had two small regressions on the Intel runner (8 MiB and 512 MiB); its overall range was 0.973–1.111×. The 64 MiB set fits the Intel LLC but exceeds the AMD LLC; 512 MiB exceeds all observed LLCs.
- The 16/64-row cases repeatedly invoke the existing four-row primitive; they are not dedicated 16/64-row kernels. This is promising evidence for batching the four-row primitive, not a universal dispatch win. It remains a kernel microbenchmark, not an end-to-end RoninCPU result.
- External full-model baseline: pinned llama.cpp served 50/50 Qwen3.5 4B Q4_K_M holdout prompts on an AMD EPYC 7763 runner (4 logical CPUs). llama-bench measured 21.97 prompt tok/s and 9.40 decode tok/s; the persistent holdout measured 2.29 s median TTFT, 18.90 tok/s median prefill, 9.09 tok/s median decode and 11.46 GiB peak RSS. Nine responses reached the 256-token cap. This validates the baseline harness only; see [full report](LLAMA_SERVER_FULL_HOLDOUT.md).
- Remaining gates: sanitizers and edge cases, same-host comparison against the pinned llama.cpp kernel, then minimal GGUF/operator integration and logits parity.

### Scope boundary

Web research, assistant UI, dataset collection, model training and image generation are not runtime-core deliverables. Keep them separate or historical so they do not obscure the RoninCPU mission.

---

## Castellano

### Misión

Construir un runtime nativo de inferencia CPU, consciente de la cuantización, para modelos de lenguaje modernos. Empezar por kernels correctos de bajo nivel y añadir después operadores tensoriales, ejecución GGUF, corrección a nivel de modelo, planificación y rendimiento integral. llama.cpp es una referencia externa de comparación e interoperabilidad, no una dependencia oculta de la implementación.

### Reglas innegociables

- Un benchmark de kernel no es un benchmark de inferencia.
- No se afirmará rendimiento sin ejecuciones reproducibles y evidencias originales.
- Cada ruta optimizada necesita validación independiente.
- Comparar con el mismo host, hash de modelo, prompt, contexto, hilos y condiciones de compilación.
- Registrar mediana y p90 con al menos tres repeticiones medidas tras el calentamiento.
- Conservar fallos, timeouts, OOM y regresiones.
- Seleccionar solo capacidades CPU detectadas en tiempo de ejecución.
- Documentar explícitamente código, formatos y licencias de terceros.

### Arquitectura y estado

| Capa | Responsabilidad | Estado |
|---|---|---|
| Detección CPU | Detección ISA y dispatch seguro | Prototipo |
| Kernels cuantizados | Q4_0, Q4_K × Q8_K y futuros formatos | Prototipo |
| Operadores tensoriales | GEMV/GEMM, norm, RoPE, atención, MLP | No implementado |
| Lector GGUF | Metadatos, tensores, mmap, validación | Prototipo |
| Grafo de ejecución | Construcción y planificación | No implementado |
| KV cache | Reserva, layout, cuantización, reutilización | No implementado |
| API runtime | Cargar, tokenizar, prefill, decode, cancelar | No implementado |
| Harness benchmark | Corrección, latencia, throughput, memoria | Parcial |

### Hitos y criterios de aceptación

**R0 — Corrección de kernels (completo)**
- Escalas, mínimos, valores cuantizados y casos límite aleatorios, incluidos FP16 cero, subnormal y máximo finito.
- Paridad directa con GGML canónico Q4_K × Q8_K.
- Ejecutar el oráculo independiente y el selector de dispatch con ASan/UBSan; probar el orden escalar, AVX2 y VNNI sin ejecutar instrucciones no soportadas.
- Mediciones en caché, con expulsión de caché y de streaming.
- ASan/UBSan pasó para el oráculo independiente de 10.000 casos, el selector de dispatch, el round-trip de layout y los fixtures de casos límite (ejecución Actions 48333454593).
- Salida: paridad independiente en casos aleatorios y extremos, sanitizers limpios y harness estable.

**R1 — GEMV multibloque/multifila**
- Cuatro, dieciséis y sesenta y cuatro filas, agrupadas mediante el primitivo validado de cuatro filas; son llamadas agrupadas, no kernels 16/64 dedicados.
- Añadir una proyección real de 4096×4096 y comparar tamaños de tile por filas; medir por separado el coste de empaquetado y el cómputo estable.
- Ya existe un adaptador GGUF TensorView que valida tipo Q4_K, forma 2-D [K,N], bloques de 256 valores, alineación de cuatro filas y tamaño exacto del payload; empaqueta directamente desde mmap a block-major sin vector intermedio en layout original. Una fixture GGUF realista con mmap → TensorView → block-major pasó el workflow de lector/oráculo/sanitizers (Actions 48337103078). No modifica el GGUF y aún no está conectado a la carga automática del modelo. Un A/B de empaquetado de 9 MiB en tres runners pasó (48338156065): el empaquetado directo desde mmap tardó 0,690–1,899 ms de mediana, frente a 9,821–10,150 ms materializando y empaquetando (5,2–14,6× más rápido), con ~9 MiB menos de RSS máximo y checksums completos idénticos. Sigue siendo una prueba sintética de carga, no una medición de carga de modelo completo.
- El benchmark con tensores reales del Qwen3.5-4B Q4_K_M fijado pasó en tres runners EPYC de 4 vCPU (Actions 48340901696; SHA-256 del modelo `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`). En `token_embd.weight` (358 MB), el empaquetado directo desde mmap fue 2,10–2,12× más rápido que materializar+empaquetar (129–155 ms frente a 274–325 ms) y redujo el pico de RSS unos 341 MiB. En `blk.0.ffn_down.weight` (13,3 MB), fue 7,98–9,77× más rápido (1,02–1,40 ms frente a 9,99–11,72 ms) y redujo el pico de RSS unos 12,6 MiB. Once muestras por variante; medianas/p90 y checksums completos idénticos. Esto mide solo empaquetado, no carga completa ni tokens/s de inferencia.
- Se comparó un empaquetado transpose con scratch acotado y tiles 16/64/256 en los mismos tensores reales y tres CPUs EPYC (Actions 48342374123). Todas las variantes pasaron la paridad de checksum, pero fueron consistentemente más lentas que el empaquetado directo source-major desde mmap: ~23–35 % más lentas en el embedding de 358 MB y ~74–195 % en la proyección FFN de 13,3 MB. Mantener el empaquetado directo source-major como predeterminado; no promover el candidato tiled.
- Comparar el layout GGUF original con cualquier layout preempaquetado/intercalado, incluyendo memoria adicional y tiempo de carga.
- Medir sin prefetch frente a distancias de 2/8/32 bloques en varios working sets y familias CPU. La evidencia actual no justifica activar prefetch por defecto; la ganancia de activación compartida depende de CPU y forma.
- Informar ns/salida, ancho de banda efectivo, checksums, mediana/p90 y varianza. Comparar con llama.cpp fijado en el mismo host.
- Evidencia actual: la ruta sintética 4096×4096 con layout block-major y activaciones compartidas superó a AVX2 row-major un 10,9–13,1 % en la primera matriz y un 12,0–12,5 % en la repetición; seis ejecuciones cubrieron EPYC 7763/9V74 y Xeon 6975P-C/8573C con checksums idénticos. Empaquetar una matriz de 9 MiB costó 3,5–4,9 ms.
- El selector por kernel elige VNNI, AVX2 o escalar según las capacidades detectadas; todavía no es dispatch de todo el runtime. Ya existe un kernel VNNI validado de cuatro filas, pero elegir siempre la ISA más ancha no es lo más rápido: AVX2 compartiendo cuatro filas superó a VNNI compartiendo cuatro filas ~13 % en Xeon 6975P-C, mientras que VNNI solo ganó ~1 % en EPYC 9V74. EPYC 7763 no dispone de VNNI. Hay que implementar selección por CPU y forma; no asumir que VNNI gana.
- El skipping de bloques Q8_K con cero exacto pasó paridad con el oráculo escalar. Con 25 % de bloques cero, las mejoras medidas fueron ~24,6–25,0 % en Xeon 6975P-C y EPYC 9V74; el baseline de EPYC 7763 fue ruidoso. Con 50 %, las mejoras fueron ~49,5–50,4 % en los tres runners. La dispersión real de activaciones sigue sin medirse; no se salta por umbral de casi cero.
- La repetición de 11 muestras con mediana y p90 nearest-rank pasó en tres runners (Actions 48336115395); una segunda repetición en dos réplicas Xeon 6975P-C y una Xeon 8573C también pasó (48336579164). AVX2 de cuatro filas fue ~14–19 % más rápido que VNNI de cuatro filas en esas CPUs Intel. El skipping exacto repitió ~23,9–25,2 % de mejora con 25 % de bloques cero y ~49,5–51,5 % con 50 % de bloques cero.
- El empaquetado directo desde bytes de un tensor GGUF mapeado a block-major pasó las pruebas de tamaño, round-trip y tamaño inválido con ASan/UBSan (Actions 48336608574); el helper aún no está integrado en la carga del modelo.
- **Comparación de kernel upstream en el mismo host completada** (Actions 48349660161), commit fijado de llama.cpp `756aea708a097e27c1aa437c4f1a2059c592ab8a`. Tres runners de 4 vCPU; proyección sintética Q4_K × Q8_K de 4096×4096, 16 bloques/fila y 11 repeticiones; todas las variantes pasaron la paridad de salida completa y compartieron checksum `-7200220.217`. GGML x86 upstream midió 4,43 ns/bloque de salida en EPYC 9V45, 8,19 ns en EPYC 7763 y 7,33 ns en Xeon 6975P-C. El AVX2 compartido de cuatro filas de RoninCPU midió 12,77, 22,88 y 16,48 ns (2,25–2,89× más lento); AVX2 row-major midió 14,81, 25,86 y 19,11 ns. La referencia genérica upstream midió 21,45–69,52 ns, lo que confirma que la ruta x86 de GGML está sustancialmente optimizada. El coste de empaquetado block-major fue 3,34–4,55 ms y se informa por separado. Es un resultado de kernel/proyección sintética, no de una capa de modelo ni de tokens/s. **No promover el kernel actual de RoninCPU como más rápido que llama.cpp.**
- **Kernel full-row v7 con escalas preparadas integrado en main** (PR #30, commit `31e0422`). Expande una vez los metadatos scale/min de Q4_K y los reutiliza en sucesivas operaciones GEMV. Seis ejecuciones independientes en runners de 4 vCPU (EPYC 7763, EPYC 9V74 y Xeon 6975P-C) superaron la proyección GGML x86 fijada entre un 4,2 y un 12,2 %, con paridad exacta frente al oráculo genérico GGML. El almacenamiento preparado aumenta un 2,78 %; la preparación midió 3,81–5,22 ms para la matriz sintética 4096×4096 y la amortización estimada en esa fixture es de 75–188 proyecciones repetidas. v7 sigue siendo experimental: son pesos sintéticos, no una capa real ni inferencia completa. El siguiente gate es una proyección Q4_K de un tensor GGUF real de Qwen3.5-4B, con pesos del modelo, activaciones Q8_K deterministas, preparación fría, reutilización en caliente, RSS máximo y paridad/rendimiento frente a GGML fijado. R1 sigue abierto hasta superar esa prueba con tensor real.
- Salida: paridad numérica y perfil documentado de caché/streaming, sin afirmar una mejora universal entre CPUs; la comparación upstream en el mismo host ya está hecha, pero la paridad/victoria de rendimiento sigue pendiente.

**R2 — Lector GGUF y capa tensorial**
- Analizar metadatos/tensores defensivamente; validar offsets, formas, alineación, tipos y límites, incluyendo aritmética comprobada de dimensiones y bytes.
- Rechazar explícitamente tipos no soportados y rangos de payload solapados aunque cada tensor esté dentro de los límites. Los fixtures de regresión para tipos desconocidos, dimensiones con overflow y payloads solapados pasan el workflow completo de validación, incluida la prueba del lector GGUF (Actions 48341113342).
- Evitar dequantizar todos los pesos cuando sea posible fusionar operaciones.
- Salida: pruebas de archivos malformados y extracción exacta de tensores.

**R3 — Ejecución nativa directa de Qwen3.5-4B**
- El primer modelo completo será el GGUF Q4_K_M fijado de Qwen3.5-4B (revisión `8d43d97`, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`); inferencia de texto, batch 1 y contexto 2.048. No habrá desvío previo a un modelo pequeño.
- Arquitectura híbrida de 32 capas: 24 bloques Gated DeltaNet recurrentes y 8 de atención completa con GQA, patrón 3:1; SwiGLU, MRoPE parcial y embeddings/salida compartidos.
- Orden: lector GGUF/mmap y tokenizer → operadores comunes → convolución y estado recurrente DeltaNet → atención completa con RoPE parcial y KV cache → grafo híbrido, normalización final y logits.
- Validar metadatos y tensores del GGUF real con `qwen35_gguf_inspect.cpp`; después comparar operadores, estados recurrentes, salidas por capa y logits con llama.cpp.
- Excluir visión y MTP de la primera entrega de texto. Salida: logits y siguiente token greedy concordantes, pruebas de estado/cache limpias y ejecución completa del holdout de 50 prompts.

**R4 — Runtime y planificador**
- CLI/API local estable, ciclo de vida del modelo, memoria acotada, política de hilos, cancelación y diagnóstico.
- Soporte explícito de tokenizer y chat templates.
- Primero latencia batch=1; batching como línea independiente.
- Salida: ejecución repetible y gestión robusta de fallos.

**R5 — Rendimiento integral**
- Harness de referencia externa ya medido: Qwen3.5 4B Q4_K_M, ejecución persistente de llama.cpp con 50 prompts; consulta el [baseline completo](LLAMA_SERVER_FULL_HOLDOUT.md).
- Hito pendiente: ejecutar el mismo modelo/holdout en RoninCPU y comparar en el mismo host; todavía no se afirma ninguna mejora end-to-end de RoninCPU.
- Mismo artefacto/hash del modelo y mismo host frente a llama.cpp fijado.
- Informar carga, tokens/s de prefill/decode, TTFT, latencia total y RSS máximo.
- Al menos tres repeticiones medidas tras el calentamiento.
- Salida: mejora reproducible en una carga definida con paridad y estabilidad aceptables. Publicar victorias y derrotas.

**R6 — Recuperación nativa CPU y RAG integral**
- Añadir un encoder multilingüe pequeño y fijado; medir por separado la latencia de embedding de una consulta y el throughput por lotes, incluyendo tokenización.
- Construir una referencia determinista de búsqueda vectorial exacta (primero FP32 y después INT8 adaptado a SIMD; explorar menos bits solo midiendo el impacto en recall), con paridad frente a un oráculo escalar e incluyendo top-k en el tiempo.
- Añadir una referencia ANN fijada, por ejemplo HNSW; informar tiempo de construcción/carga del índice, memoria residente, latencia p50/p95 y Recall@k/nDCG@10.
- Escalar pruebas sintéticas de sistemas a 10k, 100k y 1M vectores; después validar recuperación semántica con un corpus español/multilingüe versionado y juicios de relevancia.
- Integrar recuperación, empaquetado de documentos, prefill y decode del LLM en una única ruta de petición CPU.
- Informar tiempos por etapa (embedding, recuperación, reranking opcional, preparación del prompt, prefill/TTFT y decode), p50/p95 end-to-end, RSS máximo y calidad de recuperación. Separar arranque/carga del índice de las consultas en caliente.
- No asumir que Q4_K × Q8_K acelera la búsqueda vectorial: la similitud vectorial y la inferencia de embeddings necesitan sus propios kernels, cuantizaciones y validaciones de corrección/calidad.
- Salida: benchmark RAG CPU integral reproducible, con datos/modelos fijados, al menos tres ejecuciones, métricas de calidad de recuperación y una referencia CPU configurada justamente. Publicar victorias y derrotas; no multiplicar mejoras aisladas para inventar ganancias RAG.

**R7 — Investigación avanzada CPU**
- NUMA/afinidad, prefetch, cache blocking y layouts tensoriales.
- Cuantización KV con compromisos medidos de calidad/memoria.
- Kernels ternarios solo para pesos ternarios compatibles.
- Decodificación especulativa solo tras medir el punto de equilibrio draft/verify.
- Salida: función probada y medida frente a RoninCPU anterior y referencia externa.

### Contrato de benchmark

Registrar commit y estado dirty; CPU/ISA/núcleos/RAM; SO/compilador/flags; ruta dispatch; dimensiones, cuantización, strides y alineación; calentamientos/repeticiones/mediana/p90/varianza; referencia/tolerancia/checksums/casos; repositorio/revisión/archivo/SHA-256/tokenizer/contexto/prompt/hilos del modelo; carga/prefill/decode/TTFT/latencia/RSS cuando proceda. Las métricas ausentes son null, nunca cero. Los fallos permanecen visibles.

### Evidencia actual

- Q4_0 AVX2: 2,53× frente al microbenchmark escalar del proyecto en AMD EPYC 7763.
- Q4_K × Q8_K: AVX2 6,62× y AVX-512 VNNI 6,89× frente al microbenchmark escalar del proyecto en Intel Xeon 6975P-C.
- Paridad independiente con la aritmética genérica GGML: PASS en 10.000 pares de bloques aleatorios (run 48299588931).
- La matriz GEMV Q4_K de tres réplicas (Actions run 48304689059) cubrió working sets de 16 KiB, 256 KiB, 8 MiB, 64 MiB y 512 MiB con 4/16/64 filas. Los 45 casos pasaron paridad escalar/AVX2/activaciones compartidas y checksums en dos runners AMD EPYC 9V74 (L3 32 MiB) y un Intel Xeon 6973P-C (L3 480 MiB).
- La ruta compartida mejoró todos los casos de 16 y 64 filas en las tres réplicas. Rangos: 1,066–1,228× para 16 filas y 1,008–1,150× para 64 filas. Con cuatro filas hubo dos pequeñas regresiones en Intel (8 MiB y 512 MiB); el rango total fue 0,973–1,111×. Los 64 MiB caben en la LLC Intel pero superan la AMD; 512 MiB supera todas las LLC observadas.
- Los casos de 16/64 filas reutilizan repetidamente el primitivo existente de cuatro filas; no son kernels dedicados de 16/64 filas. Es una señal prometedora para agrupar el primitivo de cuatro filas, no una política universal de dispatch. Sigue siendo un microbenchmark de kernel, no velocidad integral de modelos ni comparación contra llama.cpp.
- Lector GGUF v2/v3 de metadatos/descriptores (PR #25) y vistas mmap de solo lectura/sin copia de tensores (PR #26) integrados, con límites, alineación y comprobación de tamaños para tipos conocidos; aún no hay operadores ni forward pass.
- Workflow persistente de cuatro modelos GGUF con llama-server integrado (PR #24); ejecución principal Actions 48308553999 en curso. Es una referencia llama.cpp, no ejecución de modelos con RoninCPU.
- Siguientes puertas: mmap/lectura de payloads GGUF; tokenizer/chat template; operadores y primera arquitectura; paridad de tensores intermedios/logits frente a llama.cpp.

- Comparación directa Q4_K × Q8_K contra GGML upstream fijado (Actions 48359569709, 3 runners, 31 repeticiones): la ruta AVX2 full-row con scale-shuffle v5 fue 6,3–8,2% más lenta que GGML en dos AMD EPYC 9V74; la ruta FP16-table v3 quedó 1,9% por delante en un Intel Xeon 6975P-C (margen pequeño, no victoria general). Todos los candidatos pasaron paridad frente al oráculo genérico GGML y checksums idénticos.
- El resultado depende de CPU: v5 fue 8–12% más rápido que v3 en AMD, mientras v3 fue aproximadamente 5% más rápido que v5 en Intel. El selector experimental por fabricante (AMD → v5; otros → v3) pasó tres runners adicionales (Actions 48360084796, 31 repeticiones): quedó a 0,2% de GGML en Intel Xeon 6975P-C y 1,6% por detrás en Intel Xeon 8370C; en AMD EPYC 9V74 quedó 9,1% por detrás. Es una heurística de laboratorio, no una victoria global ni dispatch de runtime completo.
- El full-row AVX-512 VNNI fue 2,3–2,4× más lento que GGML donde estuvo disponible. El selector Q4_K experimental prefiere AVX2 cuando está disponible; VNNI queda como fallback experimental, no como selección por defecto.
- El kernel full-K de cuatro filas que intentaba compartir cargas Q8_K fue 18–33% más lento que el mejor full-row y se descartó (Actions 48358918053). Estos resultados son de proyección sintética/kernel, no de inferencia integral ni tokens/s; R5 sigue pendiente de ejecutar RoninCPU sobre el mismo GGUF y holdout que llama.cpp.

### Límites del proyecto

La investigación web, la interfaz de asistente, la recopilación de datasets, el entrenamiento y la generación de imágenes no son entregables del núcleo del runtime. Deben mantenerse separados o como trabajo histórico para no ocultar la misión de RoninCPU.

## Cross-cutting engineering lesson: Anthropic's Python-to-Rust migration (2026-12-09)

Anthropic's November 25, 2026 engineering write-up describes migrating its Messages API request path from Python to Rust. The reported gains (about 70% less CPU per request, over 80% less memory per request, and about 20% lower median time-to-first-token) apply to the API service surrounding model execution; they are **not** evidence that Rust makes the model's matrix kernels or token generation intrinsically faster.

Adopt the transferable method, not the headline numbers:

- Keep the hot quantized math in native kernels; evaluate Rust for a future control-plane/runtime layer (request parsing, tokenizer orchestration, scheduling, streaming, cancellation and memory ownership) only after R3/R4 provide stable interfaces.
- Build a replayable parity harness before a language migration. Feed identical tokenized requests and identical captured model outputs to both implementations, then compare normalized intermediate events and final streamed responses.
- Add shadow-mode comparisons and privacy-safe mismatch fingerprints. Do not log prompts or customer content to identify a divergence.
- Turn every confirmed mismatch into a regression test and a migration rule; keep human review for semantic changes.
- Measure CPU/request, allocations/RSS, TTFT and full request latency separately from model prefill/decode tokens/s. Never add the API-layer percentage to a kernel speedup.

This is a future R4/R5 evaluation, not a reason to rewrite the current C++ kernel prototype now. The first gate is a stable end-to-end RoninCPU request path with a pinned llama.cpp reference and deterministic replay.
