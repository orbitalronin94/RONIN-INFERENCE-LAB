# Upstream-first runtime strategy / Estrategia basada en upstream

**Decision:** stop building a second general-purpose inference stack. Use `ggml-org/llama.cpp` as the execution base and keep Ronin as a small, measurable CPU optimization layer.

## Why this change

The native Ronin work has demonstrated that a full Qwen3.5-4B forward path is possible, including the 32-layer hybrid schedule (24 Gated DeltaNet recurrent blocks and 8 full-attention blocks), GGUF mmap access and tokenizer-driven greedy decoding. The latest recorded text-prompt probe matched the reference's top-1 IDs for the prompt and four generated tokens. However, the remaining logit MAE (~0.06) is not numerical parity, and there is no accepted end-to-end throughput win.

Reimplementing GGUF, tokenizer/BPE, chat templates, sampling, graph scheduling, KV cache, recurrent-state lifecycle and server APIs duplicates a large, mature surface area. That is not the shortest path to a faster product.

## Upstream anchor

- Repository: https://github.com/ggml-org/llama.cpp
- Initial reproducible anchor: `756aea708a097e27c1aa437c4f1a2059c592ab8a`
- Anchor date: 2026-12-09
- Upstream license at this revision: MIT; preserve the ggml authors' copyright and license notices in copied files.
- Ronin's existing MIT license remains for Ronin-authored files. Track each imported file and third-party dependency separately; model-weight licenses remain independent.

The pinned commit is a reproducibility anchor, not a permanent claim that it is the fastest upstream revision. Later upgrades require a separate baseline run.

The Ronin repository uses SHA-256 Git object IDs while upstream llama.cpp uses SHA-1. The manual-only workflow `.github/workflows/bootstrap-upstream-base.yml` therefore translates the complete pinned upstream commit graph with `git fast-export` / `git fast-import` into Ronin's SHA-256 object format before publishing `ronin-upstream-base`. The branch head will have a new 64-character object ID; the original upstream SHA-1 pin remains `756aea708a097e27c1aa437c4f1a2059c592ab8a`. The import workflow records the original-to-imported head mapping and refuses to overwrite a different existing branch. It must be run manually; the branch is not claimed to exist until post-push verification passes.

## Keep from llama.cpp

Use upstream for:
- GGUF parsing, tensor metadata, mmap and model loading;
- tokenizer, chat templates and prompt handling;
- model architecture implementations and graph construction;
- KV cache, recurrent state where upstream supports it, scheduling and batching;
- sampling, grammar constraints, server/CLI and diagnostics;
- quantization formats, CPU feature detection and safe dispatch unless a measured Ronin replacement wins.

## Keep from Ronin

Retain only independently validated deltas that can be integrated behind existing GGML interfaces:
- Q4_K × Q8_K kernels and their scalar oracle;
- row-major full-row GEMV / activation reuse candidates;
- direct mmap preparation only where it beats upstream after including preparation cost and memory overhead;
- CPU/shape-aware dispatch only when it beats upstream on complete projections;
- a small, model-specific patch set where the generic path demonstrably leaves performance on the table.

Do not maintain a parallel GGUF reader, tokenizer, scheduler, sampler, graph engine or server unless a concrete upstream limitation justifies it.

## First integration target

Qwen3.5-4B Q4_K_M, exact model revision and SHA-256 already recorded in the benchmark manifests.

1. Build pristine upstream at the pinned revision on the runner.
2. Integrate exactly one Ronin delta into the corresponding upstream GGML CPU operation.
3. Run paired `llama-bench` prefill/decode and deterministic output smoke on the same runner, model bytes, compiler flags and thread count.
4. If the short gate wins, run the full 50-prompt holdout and collect TTFT, p50/p95 latency, load time and peak RSS.
5. Keep the patch only if correctness passes and the complete workload improves. Include dispatch, packing/preparation and memory costs; no microbenchmark-only promotion.

The first candidate is now a minimal AVX-512 VNNI implementation inside upstream's existing x86 `ggml_vec_dot_q4_K_q8_K` operation. It preserves the scheduler ABI, `nrows=1`, `nrc=1`, upstream AVX2 path and generic fallback; runtime feature detection is cached outside the row hot path. The manual paired workflow `.github/workflows/benchmark-upstream-q4k-vnni.yml` builds pristine and patched upstream variants and compares full-model Qwen3.5 prefill/decode plus deterministic output smoke. The prepared full-row GEMV/cache path remains a later candidate. Do not assume AVX-512/VNNI wins over AVX2; measurements decide.

## Experiment policy

- One model, one runner, sequential A/B, 4 threads initially.
- One hypothesis per change; no 10-way matrix or parallel tournament.
- Workflows run only by `workflow_dispatch` while the new path stabilizes.
- Keep a clean upstream build and a Ronin-patched build as separate artifacts.
- Report median and p90 from at least five interleaved repetitions after warmup.
- Preserve failures and raw CSV; never promote a change from a kernel ratio alone.

## Acceptance gate

A Ronin patch is mergeable only when:
1. upstream and patched builds compile from pinned commits;
2. tensor/logit or generated-token correctness meets the declared tolerance;
3. the 50-prompt holdout completes without failures;
4. full-model prefill/decode, TTFT, p50/p95 and peak RSS are reported;
5. the gain survives at least three independent runner executions or is clearly scoped to one CPU family;
6. the patch is smaller and easier to maintain than the upstream subsystem it replaces.

## Castellano

**Decisión:** dejar de construir un segundo runtime generalista. La base de ejecución será `ggml-org/llama.cpp`; Ronin será una capa pequeña de optimizaciones CPU medibles.

El trabajo nativo no se tira: ya hay un forward Qwen3.5-4B de 32 capas híbridas, carga GGUF por mmap y una prueba de prompt con generación greedy cuyos IDs top-1 coinciden con la referencia en el caso probado. Pero el MAE de logits (~0,06) aún no es paridad numérica y no hay una victoria de rendimiento integral aceptada.

Duplicar lector GGUF, tokenizer/BPE, plantillas de chat, muestreo, grafo, KV cache, estado recurrente, scheduler y servidor es mantener dos motores. No es el camino corto.

El repositorio Ronin usa IDs de objetos Git SHA-256 y llama.cpp upstream usa SHA-1. Por eso el workflow manual traduce el historial completo mediante fast-export/fast-import antes de publicar `ronin-upstream-base`. El HEAD importado tendrá un ID SHA-256 nuevo de 64 caracteres; el pin upstream original sigue siendo `756aea708a097e27c1aa437c4f1a2059c592ab8a`. El workflow registra ambos IDs y no sobrescribe una rama distinta.

### Lo que heredamos

GGUF y mmap, tokenizer, chat templates, arquitectura y grafo, KV cache/estado recurrente, scheduler, batching, sampling, CLI/servidor, formatos de cuantización y dispatch seguro de CPU.

### Lo que conservamos de Ronin

Solo kernels Q4_K/Q8_K, GEMV full-row y reutilización de activaciones, preparación directa desde mmap y dispatch que demuestren ventaja frente a la implementación real de upstream. Se integran en las operaciones GGML existentes; no mantenemos subsistemas duplicados.

### Primer experimento

Qwen3.5-4B Q4_K_M. Compilar upstream limpio, integrar un único delta Ronin y repetir A/B secuencial en el mismo runner. Primera hipótesis: helper AVX-512 VNNI mínimo dentro de `ggml_vec_dot_q4_K_q8_K`, manteniendo ABI, AVX2 y fallback genérico. El GEMV Q4_K full-row preparado queda como segunda hipótesis. Si el gate corto gana, ejecutar el holdout completo de 50 prompts y contabilizar preparación, memoria y carga.

### Regla de aceptación

Una mejora solo se conserva si compila, pasa corrección, completa el holdout y mejora tokens/s integral, TTFT/latencias y/o RSS en mediciones repetidas. Un microbenchmark no basta.

El torneo nativo Qwen3.5 de diez variantes terminó sin victoria: la mejor configuración VNNI/4 hilos dio 3,06 tok/s frente a 10,14 tok/s de llama.cpp (0,302×). Se descarta el runtime nativo como ruta de producción; no es una prueba del nuevo kernel VNNI integrado en upstream. Ver [el informe medido](QWEN35_NATIVE_DECODE_TOURNAMENT_2026-12-09.md).

Mientras se estabiliza esta arquitectura, los workflows quedan bajo ejecución manual; nada de torneos paralelos ni matrices automáticas.
