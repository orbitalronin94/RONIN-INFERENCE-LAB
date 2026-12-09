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

The Ronin repository uses SHA-256 Git object IDs while upstream llama.cpp uses SHA-1. A direct history conversion failed on an upstream submodule gitlink, so `.github/workflows/bootstrap-upstream-base.yml` now publishes a **SHA-256 source snapshot** on `ronin-upstream-base`. It copies the exact pinned working tree and flattens pinned submodule working-tree contents; it does not claim to preserve upstream commit history. `RONIN_UPSTREAM_PIN.md` records the original SHA-1 pin `756aea708a097e27c1aa437c4f1a2059c592ab8a`, while the snapshot branch has its own SHA-256 commit ID. The workflow refuses to overwrite a branch with a different source pin. It must be run manually; the branch is not claimed to exist until post-push verification passes.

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

## Speed-only engineering rule (2026-12-09)

**No performance regression is allowed into the llama.cpp fork.** This is a hard merge gate, not a preference.

- Do not change upstream code merely to add a Ronin feature, abstraction, cache, dispatch path or alternative kernel.
- A candidate may exist on an isolated experiment branch, but it is not part of the maintained runtime until a paired benchmark proves it faster.
- First require correctness and build stability. Then require a positive speed result on the exact workload the change targets. Finally require no unacceptable regression in the other workload (prefill vs decode), startup/load time, p50/p95 latency or peak RSS.
- Include setup, packing, preparation, synchronization, cache misses and extra memory in the candidate's total cost. Report warm-only numbers separately and never use them as the sole promotion basis.
- If the confidence interval overlaps zero, the result is inconclusive: do not merge. Repeat or discard.
- If a patch is faster only on a documented CPU/ISA family, keep it behind safe dispatch and retain upstream fallback; do not make it the universal default.
- Remove any candidate that fails the full-model speed gate, even if its microbenchmark wins.
- Roadmap work continues in parallel through profiling, reproducible baselines, test coverage, upstream sync and documentation; none of those tasks authorizes a slower runtime patch.

## First integration target

Qwen3.5-4B Q4_K_M, exact model revision and SHA-256 already recorded in the benchmark manifests.

1. Build pristine upstream at the pinned revision on the runner.
2. Integrate exactly one Ronin delta into the corresponding upstream GGML CPU operation.
3. Run paired `llama-bench` prefill/decode and deterministic output smoke on the same runner, model bytes, compiler flags and thread count.
4. If the short gate wins, run the full 50-prompt holdout and collect TTFT, p50/p95 latency, load time and peak RSS.
5. Keep the patch only if correctness passes and the complete workload improves. Include dispatch, packing/preparation and memory costs; no microbenchmark-only promotion.

The current best kernel candidate is prepared-scale AVX2 full-row V7, not VNNI. Two separate three-runner synthetic projection tournaments measured 1.062×–1.102× and 1.051×–1.083×, with matching checksums. A real Qwen3.5 Q4_K tensor test measured about 1.046×–1.080× with synthetic Q8_K activations. These are not full-model results. The first V7 representation stores a full prepared block (148 bytes versus 144 canonical bytes); if retained as a separate buffer alongside the mmap-backed GGUF tensor, it duplicates almost the entire Q4_K payload. The earlier +2.78% figure compares representation sizes and is not the total extra RSS. The next experiment therefore stores only 16 unpacked scale/min bytes per block (11.1% of canonical Q4_K payload size) and reads `d`, `dmin` and `qs` directly from the original tensor. This metadata-only sidecar is a new hypothesis, not yet benchmarked. See [the sidecar design and acceptance gate](UPSTREAM_Q4K_PREPARED_META_SIDECAR_2026-12-09.md). VNNI is rejected (about 2.5×–3.3× slower than upstream across three CPUs). The next task is to determine whether the metadata-only V7 path improves complete Qwen3.5 inference after all preparation, cache, memory and cold-start costs.

## Experiment policy

- One pinned upstream SHA, one model, same runner/toolchain/threads, and clean upstream as the immutable control.
- Hypotheses are tested in isolated patches, each derived independently from the same upstream SHA. A bounded manual tournament is allowed; no self-triggering loops or uncontrolled fan-out.
- Only hypotheses with positive, repeatable kernel/projection evidence proceed to full-model testing. Failed hypotheses are closed, not combined.
- Combine only individually winning patches, then re-run the complete paired gate; synergy is not assumed.
- Workflows run only by `workflow_dispatch`; keep a single controlled experiment active at a time unless the explicit tournament requires a small fixed matrix.
- Keep clean upstream and candidate builds/artifacts separate.
- Report median, p90, variance and paired per-run deltas from at least five interleaved repetitions after warmup.
- Preserve failures and raw artifacts. No patch is promoted from a kernel ratio alone.

## Acceptance gate

A Ronin patch is mergeable only when:
1. upstream and patched builds compile from the same pinned source and toolchain;
2. tensor/logit or generated-token correctness meets the declared tolerance;
3. the 50-prompt holdout completes without failures;
4. full-model prefill/decode, TTFT, p50/p95, load/cold-start and peak RSS are reported;
5. the paired complete-model result shows a statistically credible speed increase in its target workload, with no material regression in the other workload or end-to-end latency;
6. the gain survives at least three independent runner executions or is explicitly scoped to a CPU family/ISA;
7. all preparation, packing, cache and memory costs are included;
8. the patch is small, maintainable and has a safe upstream fallback.
A failed or inconclusive candidate is not merged.

## Castellano

**Decisión:** dejar de construir un segundo runtime generalista. La base de ejecución será `ggml-org/llama.cpp`; Ronin será una capa pequeña de optimizaciones CPU medibles.

El trabajo nativo no se tira: ya hay un forward Qwen3.5-4B de 32 capas híbridas, carga GGUF por mmap y una prueba de prompt con generación greedy cuyos IDs top-1 coinciden con la referencia en el caso probado. Pero el MAE de logits (~0,06) aún no es paridad numérica y no hay una victoria de rendimiento integral aceptada.

Duplicar lector GGUF, tokenizer/BPE, plantillas de chat, muestreo, grafo, KV cache, estado recurrente, scheduler y servidor es mantener dos motores. No es el camino corto.

El repositorio Ronin usa IDs de objetos Git SHA-256 y llama.cpp upstream usa SHA-1. La conversión directa del historial falló por un gitlink de submódulo upstream, así que `.github/workflows/bootstrap-upstream-base.yml` publicará un **snapshot de código fuente SHA-256** en `ronin-upstream-base`. Copia el árbol exacto del commit fijado y aplana el contenido de los submódulos fijados; no afirma conservar el historial upstream. `RONIN_UPSTREAM_PIN.md` registra el pin SHA-1 original `756aea708a097e27c1aa437c4f1a2059c592ab8a`, y la rama snapshot tendrá su propio ID SHA-256. El workflow no sobrescribe una rama con otro pin y debe ejecutarse manualmente.

### Lo que heredamos

GGUF y mmap, tokenizer, chat templates, arquitectura y grafo, KV cache/estado recurrente, scheduler, batching, sampling, CLI/servidor, formatos de cuantización y dispatch seguro de CPU.

### Lo que conservamos de Ronin

Solo kernels Q4_K/Q8_K, GEMV full-row y reutilización de activaciones, preparación directa desde mmap y dispatch que demuestren ventaja frente a la implementación real de upstream. Se integran en las operaciones GGML existentes; no mantenemos subsistemas duplicados.

### Regla de velocidad obligatoria\n\nNo se cambia el runtime upstream salvo para hacerlo más rápido de forma medida. Cada hipótesis vive en una rama aislada desde el mismo SHA; las que pierden o no muestran una victoria clara se eliminan. Un resultado caliente no basta: se contabilizan preparación, copias, caché, arranque, memoria y efecto en el modelo completo. Solo se combinan hipótesis que ya hayan ganado por separado, y la combinación debe volver a superar el A/B integral. El roadmap puede avanzar con profiling, tests, baseline y documentación sin introducir parches de rendimiento no demostrados.\n\n### Primer experimento

Qwen3.5-4B Q4_K_M. Compilar upstream limpio e integrar un único delta Ronin. V7 AVX2 full-row ha ganado dos torneos sintéticos intercalados en tres runners y un test de tensor Q4_K real con activaciones sintéticas; todavía no es una victoria de modelo completo. La primera representación preparada duplica casi todo el payload Q4_K si se conserva como buffer separado. El siguiente experimento usa un sidecar solo de 16 bytes de escalas/mínimos por bloque, con el payload canónico mmap intacto. Es una hipótesis nueva que debe medirse con `.github/workflows/benchmark-upstream-prepared-q4k.yml`. VNNI queda descartado: pierde 2,5×–3,3× frente a upstream. V7 solo entra en llama.cpp mantenido si el A/B integral de Qwen3.5 demuestra más velocidad neta tras incluir preparación, caché, memoria y arranque. Véase [el diseño del sidecar](UPSTREAM_Q4K_PREPARED_META_SIDECAR_2026-12-09.md).

### Regla de aceptación

Solo se conserva un cambio si compila, pasa corrección y aumenta la velocidad integral medida. No se aceptan regresiones de prefill/decode, latencia, arranque o memoria que anulen la ganancia. Un microbenchmark no basta. Las hipótesis que pierden se eliminan; solo se combinan ganadoras y la combinación debe volver a superar upstream.

El torneo nativo Qwen3.5 de diez variantes terminó sin victoria: la mejor configuración VNNI/4 hilos dio 3,06 tok/s frente a 10,14 tok/s de llama.cpp (0,302×). Se descarta el runtime nativo como ruta de producción; no es una prueba del nuevo kernel VNNI integrado en upstream. Ver [el informe medido](QWEN35_NATIVE_DECODE_TOURNAMENT_2026-12-09.md).

Mientras se estabiliza esta arquitectura, los workflows quedan bajo ejecución manual; nada de torneos paralelos ni matrices automáticas.
