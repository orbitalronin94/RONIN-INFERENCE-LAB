# Upstrepm-first runtime strptegy / Estrategia basada en upstream

**Decision:** stop building a second general-purpose inference stack. Use `ggml-org/llama.cpp` as the execution base and keep Ronin as a small, measurable CPU optimization layer.

## Why this change

The legacy standalone Ronin runtime is out of scope for this roadmap. It will not be developed as a competing general-purpose engine, and none of its speed or quality measurements qualify a llama.cpp patch. All implementation work must modify the pinned upstream llama.cpp codebase and preserve its model/runtime behavior.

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

## Speed-only engineering rule (2026-12-09)

**No performance regression is allowed into the llama.cpp fork.** This is a hard merge gate, not a preference.

- Do not change upstream code merely to add a Ronin feature, abstraction, cache, dispatch path or alternative kernel.
- A candidate may exist on an isolated experiment branch, but it is not part of the maintained runtime until a paired benchmark proves it faster.
- First require correctness and build stability. Then require a positive speed result on the exact workload the change targets. Finally require no unacceptable regression in the other workload (prefill vs decode), startup/load time, p50/p95 latency or peak RSS.
- Include setup, packing, preparation, synchronization, cache misses and extra memory in the candidate's total cost. Report warm-only numbers separately and never use them as the sole promotion basis.
- If the confidence interval overlaps zero, the result is inconclusive: do not merge. Repeat or discard.
- If a patch is faster only on a documented CPU/ISA family, keep it behind safe dispatch and retain upstream fallback; do not make it the universal default.
- Microbenchmark wins are not evidence and do not rescue a candidate that fails the full-model speed gate.
- Roadmap work continues in parallel through profiling, reproducible baselines, test coverage, upstream sync and documentation; none of those tasks authorizes a slower runtime patch.


## Current pristine Qwen3.5 baseline

The first clean 50-prompt upstream holdout completed in [run 48414330093](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48414330093): AMD EPYC 9V45, 4 threads, prefill 56.039 tok/s, decode 11.881 tok/s, 50/50 prompts completed, median TTFT 1.043 s, peak child RSS 11.46 GiB. See [baseline v2](../benchmarks/results/2026-12-09-qwen35-4b-cpu-baseline-v2.md). This is repeat 1 of 3; two independent repeats remain before the baseline is considered stable.

## First integration target

Qwen3.5-4B Q4_K_M, exact model revision and SHA-256 already recorded in the benchmark manifests.

1. Build pristine upstream at the pinned revision on the runner and establish the 50-prompt Qwen3.5 full-model baseline.
2. Create each hypothesis as an isolated patch from that exact pristine SHA; keep upstream as the control and fallback.
3. Test every hypothesis directly on the complete model. Run paired/interleaved 50-prompt holdout A/B, alternating baseline/candidate order, with at least five measured repetitions after warmup.
4. Do not use tensor, projection, synthetic-activation or `llama-bench` microbenchmark results to rank, filter or promote hypotheses. Those measurements have already produced a false lead: local Q4_K gains did not improve full-model inference.
5. Charge all model load, preparation, cache construction, allocations, memory and cold-start costs. Compare end-to-end wall time and per-prompt latency first; also report prefill/decode, TTFT, p50/p95, RSS, failures and generated-token agreement.
6. Keep a patch only if the complete workload is repeatably faster without a material regression elsewhere. Combine only individual full-model winners, then repeat the same complete-model A/B gate.

The current preferred candidate is **V8 AVX2 full-row with a scale-only sidecar**, not V7 full-copy or VNNI. V8 passed the independent 10,000-block reference test and beat upstream on all nine real-Q4_K tensor/runner comparisons: median 1.074×, range 1.042×–1.121×. Its sidecar is 1,474,560 bytes per 13,271,040-byte tensor and preparation costs 0.81–1.11 ms. Q8_K activations were synthetic; this is not yet a full-model win. Preparation costs about 3.1–5.4 ms. Memory correction: the current full sidecar is 9,699,328 bytes, in addition to the 9,437,184-byte mapped tensor; +262,144 was only a size delta. A scale-only sidecar would be about 1,048,576 bytes, estimated, and must be benchmarked. The first real-weight attempts appeared to fail on `blk.20.ffn_down.weight`, but debugging found a benchmark setup error: the standalone harness omitted `ggml_cpu_init()`, so upstream FP16 lookup tables were uninitialized and upstream returned zero. The corrected harness passed parity on three real Qwen3.5 Q4_K tensors and measured V7 at 1.032×–1.115× (median 1.069×) on one Intel Xeon 8573C, with max absolute error ~2e-6. The current full sidecar is 13,639,680 bytes per tensor, in addition to the 13,271,040-byte mapped source; +368,640 was only a size delta. A scale-only sidecar is estimated at 1,474,560 bytes per tensor. Activations were deterministic synthetic Q8_K, not captured model activations. The three-runner repeat [48420739479](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420739479) showed V7 full-copy was CPU-dependent: it beat upstream on EPYC 9V74 but lost on EPYC 7763, and its sidecar was 13,639,680 bytes per 13,271,040-byte tensor. V8 resolves that tradeoff with a 16-byte/block scale-only sidecar; [run 48422329821](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48422329821) shows all nine real-weight comparisons win. Next: integrate V8 behind the upstream Q4_K operation, retain upstream default/fallback, and run paired full-model A/B with RSS accounting. VNNI is rejected (about 2.5× slower than upstream). The next task is to determine whether V7 can be integrated with safe tensor lifetime/cache handling and still improve complete Qwen3.5 inference after all costs.

## Experiment policy

- One pinned upstream SHA, one model, same runner/toolchain/threads, and clean upstream as the immutable control.
- Hypotheses are tested in isolated patches, each derived independently from the same upstream SHA. A bounded manual tournament is allowed; no self-triggering loops or uncontrolled fan-out.
- Every hypothesis is tested directly on the complete model. Kernel/projection microbenchmarks are not used to filter or rank candidates. Failed full-model hypotheses are closed, not combined.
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

El repositorio Ronin usa IDs de objetos Git SHA-256 y llama.cpp upstream usa SHA-1. Por eso el workflow manual traduce el historial completo mediante fast-export/fast-import antes de publicar `ronin-upstream-base`. El HEAD importado tendrá un ID SHA-256 nuevo de 64 caracteres; el pin upstream original sigue siendo `756aea708a097e27c1aa437c4f1a2059c592ab8a`. El workflow registra ambos IDs y no sobrescribe una rama distinta.

### Lo que heredamos

GGUF y mmap, tokenizer, chat templates, arquitectura y grafo, KV cache/estado recurrente, scheduler, batching, sampling, CLI/servidor, formatos de cuantización y dispatch seguro de CPU.

### Lo que conservamos de Ronin

Solo kernels Q4_K/Q8_K, GEMV full-row y reutilización de activaciones, preparación directa desde mmap y dispatch que demuestren ventaja frente a la implementación real de upstream. Se integran en las operaciones GGML existentes; no mantenemos subsistemas duplicados.

### Regla de velocidad obligatoria

No se cambia el runtime upstream salvo para hacerlo más rápido de forma medida. Cada hipótesis vive en una rama aislada desde el mismo SHA; las que pierden o no muestran una victoria clara se eliminan. Un resultado caliente no basta: se contabilizan preparación, copias, caché, arranque, memoria y efecto en el modelo completo. Solo se combinan hipótesis que ya hayan ganado por separado, y la combinación debe volver a superar el A/B integral. El roadmap puede avanzar con profiling, tests, baseline y documentación sin introducir parches de rendimiento no demostrados.

### Primer experimento



### Baseline integral Qwen3.5

La primera baseline limpia de 50 prompts terminó en [run 48414330093](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48414330093): AMD EPYC 9V45, 4 hilos, prefill 56,039 tok/s, decode 11,881 tok/s, 50/50 prompts completados, TTFT mediana 1,043 s y RSS máximo 11,46 GiB. Véase [baseline v2](../benchmarks/results/2026-12-09-qwen35-4b-cpu-baseline-v2.md). Es la repetición 1 de 3; faltan dos ejecuciones independientes.

Qwen3.5-4B Q4_K_M. El mejor candidato de microkernel sintético es V7 AVX2 full-row con escalas preparadas: tres torneos independientes en tres runners muestran 1,062×–1,078×, 1,051×–1,083× y 1,069×–1,095× frente a upstream; los nueve checksums coinciden y la prueba independiente de 10.000 bloques pasó. Preparar cuesta 3,1–5,4 ms y añade 262.144 bytes para el tensor sintético probado. Sin embargo, la primera prueba con pesos Q4_K reales de Qwen3.5 falló paridad en `blk.20.ffn_down.weight` (error absoluto máximo 2,74774) antes de medir. V7 está bloqueado: primero debe pasar la corrección con pesos reales; si no, se descarta. VNNI queda descartado: su implementación actual pierde frente a upstream. Ningún parche entra en llama.cpp mantenido sin una victoria neta del modelo completo.

### Regla de aceptación

Solo se conserva un cambio si compila, pasa corrección y aumenta la velocidad integral medida. No se aceptan regresiones de prefill/decode, latencia, arranque o memoria que anulen la ganancia. Los microbenchmarks quedan fuera de la decisión: cada hipótesis va directamente al A/B de modelo completo. Solo se combinan ganadoras integrales y la combinación debe volver a superar upstream.

El torneo nativo Qwen3.5 de diez variantes terminó sin victoria: la mejor configuración VNNI/4 hilos dio 3,06 tok/s frente a 10,14 tok/s de llama.cpp (0,302×). Se descarta el runtime nativo como ruta de producción; no es una prueba del nuevo kernel VNNI integrado en upstream. Ver [el informe medido](QWEN35_NATIVE_DECODE_TOURNAMENT_2026-12-09.md).

Mientras se estabiliza esta arquitectura, los workflows quedan bajo ejecución manual; nada de torneos paralelos ni matrices automáticas.


## Full-model-only decision (2026-12-10)

The V8 scale-cache experiment is rejected for runtime integration. Although its real-tensor microbenchmarks showed approximately 1.04×–1.12× speedups, the paired 50-prompt complete-model result was effectively flat: prefill 0.9984×, decode 1.0034×, holdout wall 1.0039×, TTFT 0.9863×, RSS +37.8 MiB, with 50/50 exact outputs. This is the concrete reason for removing microbenchmarks from the candidate-selection process.

From this point forward, all optimization hypotheses go straight to full-model paired A/B against pristine upstream. Microbenchmarks may be inspected only after a full-model result to diagnose *why* a candidate won or lost; they cannot qualify, disqualify, rank or promote it. Primary success is repeatable end-to-end workload speed, not an isolated kernel rate. Workflows remain manual-only and bounded.
