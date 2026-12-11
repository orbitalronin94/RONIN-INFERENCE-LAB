# RoninCPU

**CPU inference engineering, upstream-first.**  
**Ingeniería de inferencia CPU, upstream primero.**

[English](#english) · [Castellano](#castellano)

## English

### Mission

RoninCPU is a CPU performance project built on the upstream `ggml-org/llama.cpp` execution stack. We inherit the parts that already work—GGUF loading, tokenizer, model graphs, attention and recurrent state, KV cache, scheduling, sampling, CLI and server—and keep only small Ronin patches that prove they improve complete-model inference.

We are not trying to maintain a second general-purpose runtime. The engineering goal is to make the existing engine do less work.

### Current decision and status

- Upstream anchor: `756aea708a097e27c1aa437c4f1a2059c592ab8a` (2026-12-09).
- First target: Qwen3.5-4B Q4_K_M.
- Model pin: `ggml-org/Qwen3.5-4B-GGUF`, revision `8d43d97`, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.
- The pinned upstream branch import is prepared as a manual workflow; it has **not** yet been run. Ronin uses SHA-256 Git object IDs, so the import rewrites upstream's SHA-1 history while preserving its commit graph and source tree.
- First full-model build-profile candidate: `-fomit-frame-pointer` (T05), with a **single paired 50-prompt run** showing +7.79% median decode, +2.65% median prefill and −6.23% median wall time versus pristine upstream; exact output parity, 50/50 successful prompts and no failures. This is promising but provisional until independent repeats. See [T05 evidence](docs/T05_FRAME_POINTER_OMISSION_2026-12-10.md).
- The Release build profile in the paired upstream benchmark workflow now includes `-fomit-frame-pointer`; the flag is a compiler/build setting, not a source-level runtime patch. Keep the pristine benchmark comparison available and repeat T05 before making a general CPU performance claim.

### Evidence we keep—without overclaiming

| Experiment | Recorded result | What it does and does not prove |
|---|---:|---|
| Q4_K × Q8_K scalar vs Ronin AVX2/VNNI | 6.62× / 6.89× | Against Ronin's scalar oracle, not upstream's optimized x86 kernel. |
| Four-row shared-activation microkernel | 12.5% lower median latency | Hot-cache microbenchmark only. |
| Earlier same-host Q4_K projection vs upstream x86 | Ronin was 2.25–2.89× slower | A reason to reject the old block-dot route as a replacement. |
| Prepared full-row GEMV on one real Qwen3.5 tensor | 1.046–1.138× vs upstream x86 in the recorded three-runner comparison | Single layer, synthetic Q8_K activations, with preparation and extra-memory cost; not full-model throughput. |
| Pinned llama.cpp Qwen3.5-4B full-model baseline | 21.97 prompt tok/s; 9.40 decode tok/s in llama-bench | Historical external baseline only. |
| Native Qwen3.5 decode tournament, best VNNI/4t | 3.06 tok/s vs llama.cpp 10.14 tok/s (0.302×) | Paired 72-token decode harness; native implementation loses badly and is rejected as the production path. This is not a test of the new upstream-integrated VNNI patch. |
| T05 `-fomit-frame-pointer`, Qwen3.5-4B Q4_K_M full-model holdout | Decode 7.058 → 7.608 tok/s (+7.79%); prefill 23.777 → 24.408 (+2.65%); median wall 20.665 → 19.377 s (−6.23%) | One paired GitHub-hosted runner, 50 prompts, exact output parity, 0 failures, same model SHA and 4 decode / 1 batch threads. Promising single-run evidence; independent repeats pending. [Run 48547271814](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48547271814). |

### Rules

- One model, one hypothesis and one candidate patch at a time.
- Manual benchmark workflows only while the architecture settles; no automatic tournament loops.
- Same model bytes, CPU, build flags, thread count, context, prompt order and sampling settings for A/B.
- Require tensor/logit or generated-token correctness, full-model prefill/decode, TTFT, p50/p95 latency and peak RSS.
- Include cold preparation, cached-memory overhead and load time.
- Keep upstream's implementation as the control and fallback.
- If a patch does not improve the complete workload, remove it or redesign it.

### Architecture and roadmap

- [Upstream-first architecture](docs/ARCHITECTURE.md)
- [Roadmap 3.0 — upstream-first](docs/ROADMAP.md)
- [Upstream base strategy](docs/UPSTREAM_BASE_STRATEGY.md)
- [Q4_K upstream kernel integration audit](docs/UPSTREAM_KERNEL_AUDIT_2026-12-09.md)
- [Native Qwen3.5 tournament defeat and profile](docs/QWEN35_NATIVE_DECODE_TOURNAMENT_2026-12-09.md)
- [Manual upstream branch bootstrap workflow](.github/workflows/bootstrap-upstream-base.yml)
- [Paired upstream Q4_K VNNI experiment](.github/workflows/benchmark-upstream-q4k-vnni.yml)
- [Q4_K tiled-path isolation A/B](docs/Q4K_TILED_PATH_AB_2026-12-11.md) · [workflow](.github/workflows/q4k-tiled-path-ab.yml)
- [Archived native roadmap](docs/ROADMAP_NATIVE_ARCHIVE_2026-12-09.md)
- [Archived native architecture](docs/ARCHITECTURE_NATIVE_ARCHIVE_2026-12-09.md)

### Licensing

The pinned llama.cpp revision is MIT-licensed. Preserve ggml authors' copyright and MIT notices in copied files, retain Ronin notices in original code, and track third-party and model-weight licenses separately.

---

## Castellano

### Misión

RoninCPU es un proyecto de rendimiento de inferencia CPU construido sobre el stack de ejecución upstream de `ggml-org/llama.cpp`. Heredamos lo que ya funciona —carga GGUF, tokenizer, grafos de modelo, atención y estado recurrente, KV cache, planificación, sampling, CLI y servidor— y conservamos solo parches Ronin pequeños que demuestren mejorar la inferencia de modelo completo.

No queremos mantener un segundo runtime generalista. El objetivo es que el motor existente haga menos trabajo.

### Decisión y estado actual

- Referencia upstream: `756aea708a097e27c1aa437c4f1a2059c592ab8a` (2026-12-09).
- Primer objetivo: Qwen3.5-4B Q4_K_M.
- Pin del modelo: `ggml-org/Qwen3.5-4B-GGUF`, revisión `8d43d97`, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.
- La importación de upstream a una rama propia está preparada como workflow manual; **todavía no se ha ejecutado**. Ronin usa IDs Git SHA-256, por lo que la importación reescribe los IDs del historial SHA-1 de upstream conservando su grafo de commits y el árbol fuente.
- Primera candidata de perfil de compilación a nivel de modelo completo: `-fomit-frame-pointer` (T05). Una ejecución A/B pareada de 50 prompts midió +7,79% en decode mediano, +2,65% en prefill y −6,23% en tiempo mediano total frente a upstream limpio; paridad exacta, 50/50 prompts completados y cero fallos. Es prometedor, pero provisional hasta repetirlo de forma independiente. Véase [la evidencia T05](docs/T05_FRAME_POINTER_OMISSION_2026-12-10.md).
- El perfil Release por defecto incorpora ahora `-fomit-frame-pointer`. Es una opción de compilación, no un parche del runtime. Se conserva la comparación contra upstream limpio y se repetirán las mediciones antes de afirmar una mejora general para todas las CPU.

### Evidencia que conservamos, sin inflarla

| Experimento | Resultado registrado | Qué demuestra y qué no |
|---|---:|---|
| Q4_K × Q8_K escalar vs AVX2/VNNI Ronin | 6,62× / 6,89× | Frente al oráculo escalar de Ronin, no frente al kernel x86 optimizado de upstream. |
| Microkernel de cuatro filas y activación compartida | 12,5% menos latencia mediana | Solo microbenchmark en caché caliente. |
| Comparación anterior Q4_K contra upstream x86 en el mismo host | Ronin fue 2,25–2,89× más lento | Motivo para descartar el antiguo camino block-dot como sustituto. |
| GEMV full-row preparado en un tensor Qwen3.5 real | 1,046–1,138× frente a upstream x86 en la comparación registrada de tres runners | Una capa, activaciones Q8_K sintéticas y coste de preparación/memoria; no es throughput integral. |
| Baseline de llama.cpp con Qwen3.5-4B completo | 21,97 tok/s de prompt; 9,40 tok/s de decode en llama-bench | Solo baseline externo histórico. |
| Torneo de decode nativo Qwen3.5, mejor VNNI/4h | 3,06 tok/s frente a 10,14 tok/s de llama.cpp (0,302×) | Harness pareado de 72 tokens; la implementación nativa pierde claramente y se descarta como ruta de producción. No es una prueba del nuevo VNNI integrado en upstream. |
| T05 `-fomit-frame-pointer`, holdout Qwen3.5-4B Q4_K_M completo | Decode 7,058 → 7,608 tok/s (+7,79%); prefill 23,777 → 24,408 (+2,65%); tiempo mediano 20,665 → 19,377 s (−6,23%) | Una ejecución pareada en GitHub Actions, 50 prompts, paridad exacta, cero fallos, mismo SHA del modelo y 4 hilos decode / 1 batch. Señal prometedora de una sola ejecución; faltan repeticiones independientes. [Run 48547271814](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48547271814). |

### Reglas

- Un modelo, una hipótesis y un parche candidato cada vez.
- Workflows de benchmark solo manuales mientras se estabiliza la arquitectura; nada de torneos automáticos.
- Mismos bytes del modelo, CPU, flags, hilos, contexto, orden de prompts y sampling en A/B.
- Exigir corrección de tensores/logits o tokens generados, prefill/decode integral, TTFT, latencia p50/p95 y RSS máximo.
- Contabilizar preparación en frío, memoria adicional y tiempo de carga.
- Mantener la implementación upstream como control y fallback.
- Si un parche no mejora la carga completa, se retira o se rediseña.

### Arquitectura y roadmap

- [Arquitectura upstream-first](docs/ARCHITECTURE.md)
- [Roadmap 3.0 — upstream-first](docs/ROADMAP.md)
- [Estrategia de base upstream](docs/UPSTREAM_BASE_STRATEGY.md)
- [Auditoría de integración del kernel Q4_K](docs/UPSTREAM_KERNEL_AUDIT_2026-12-09.md)
- [Derrota y perfil del torneo nativo Qwen3.5](docs/QWEN35_NATIVE_DECODE_TOURNAMENT_2026-12-09.md)
- [Workflow manual para importar la base upstream](.github/workflows/bootstrap-upstream-base.yml)
- [Experimento pareado VNNI Q4_K sobre upstream](.github/workflows/benchmark-upstream-q4k-vnni.yml)
- [A/B de aislamiento de la ruta tiled Q4_K](docs/Q4K_TILED_PATH_AB_2026-12-11.md) · [workflow](.github/workflows/q4k-tiled-path-ab.yml)
- [Roadmap nativo archivado](docs/ROADMAP_NATIVE_ARCHIVE_2026-12-09.md)
- [Arquitectura nativa archivada](docs/ARCHITECTURE_NATIVE_ARCHIVE_2026-12-09.md)

### Licencias

La revisión fijada de llama.cpp tiene licencia MIT. Al copiar archivos se conservan los avisos de copyright y licencia MIT de ggml; el código original de Ronin conserva sus avisos, y las dependencias y pesos tienen licencias independientes.
