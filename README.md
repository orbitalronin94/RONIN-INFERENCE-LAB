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
- T05 `-fomit-frame-pointer` produced one positive paired 50-prompt run (+7.79% median decode, +2.65% prefill, −6.23% median wall, exact output parity). A later three-pair repeat was mixed and did not confirm a repeatable gain (geometric-mean decode −0.28%; wall deltas −1.65%, −0.75%, +5.20%). Treat T05 as an unconfirmed build-profile hypothesis, not an established win. See [T05 evidence](docs/T05_FRAME_POINTER_OMISSION_2026-12-10.md).
- The flag is a compiler/build setting, not a source-level runtime patch. Keep it as an isolated hypothesis; do not combine it with other changes or claim a stable gain until repeat testing confirms it.

### A real kernel-level win

**Ronin V8 beat the pinned upstream x86 Q4_K kernel in isolated real-weight tensor tests.** Across nine interleaved comparisons on three runners, it delivered 1.042×–1.121× the throughput, with a 1.074× median (about 7.4% faster). It passed 10,000-block reference parity; maximum absolute output error was approximately 2e-6.

The simple explanation: for this operation, Ronin prepares a compact sidecar containing unpacked Q4_K scales, so the inner loop does less repeated unpacking work. The trade-off is extra memory (1,474,560 bytes per tested tensor) and a one-time preparation step (0.81–1.11 ms). Activations in this kernel test were deterministic synthetic Q8_K values, not live model inference.

**This is a genuine isolated-kernel win, but V8 failed the complete-model gate and is rejected for production integration.** On the 50-prompt Qwen3.5-4B A/B, median full-holdout wall speedup was only 1.0039× (effectively neutral), decode 1.0034×, prefill 0.9984×, and peak RSS rose by 37.8 MiB. Keep V8 as research evidence, not an enabled runtime path. [Full-model gate, run 48425327853](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48425327853).

### Evidence we keep—without overclaiming

| Experiment | Recorded result | What it does and does not prove |
|---|---:|---|
| Q4_K × Q8_K scalar vs Ronin AVX2/VNNI | 6.62× / 6.89× | Against Ronin's scalar oracle, not upstream's optimized x86 kernel. |
| Four-row shared-activation microkernel | **12.5% lower median latency** than four independent row calls | Hot-cache microbenchmark; a kernel-level win, not a full-model result. |
| V8 scale-only prepared Q4_K kernel on real Qwen3.5 weights | **1.042×–1.121×** vs upstream x86; median **1.074×** across nine comparisons | Three runners, 10,000-block reference parity, max absolute error ~2e-6. Uses synthetic deterministic Q8_K activations and a 1,474,560-byte sidecar per tested tensor (11.11% of source); preparation 0.81–1.11 ms. This is the clearest measured Ronin-vs-upstream kernel win, but not a full-model speedup. [Run 48422329821](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48422329821). |
| Earlier Ronin block-dot projection vs upstream x86 | Ronin was 2.25–2.89× slower | Rejected implementation; it is not the V8 kernel. |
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

### Una victoria real a nivel de kernel

**Ronin V8 superó al kernel Q4_K x86 de upstream en pruebas aisladas con tensores de pesos Qwen3.5 reales.** En nueve comparaciones intercaladas sobre tres runners logró entre 1,042× y 1,121× el rendimiento de upstream, con una mediana de 1,074× (aproximadamente un 7,4% más rápido). Superó la prueba de paridad de 10.000 bloques; el error absoluto máximo fue de aproximadamente 2e-6.

Explicado fácil: para esta operación, Ronin prepara una pequeña estructura auxiliar con las escalas Q4_K ya desempaquetadas. Así, el bucle principal evita repetir parte de ese trabajo. El precio es memoria adicional (1.474.560 bytes por tensor probado) y una preparación inicial de 0,81–1,11 ms. En esta prueba las activaciones Q8_K eran sintéticas y deterministas; todavía no era una inferencia real del modelo.

**Es una victoria aislada de kernel, pero V8 no superó el gate de modelo completo y queda descartado para integración en producción.** En el A/B de 50 prompts de Qwen3.5-4B, el ratio mediano de tiempo total fue solo 1,0039× (prácticamente neutro), decode 1,0034×, prefill 0,9984× y el RSS máximo aumentó 37,8 MiB. V8 se conserva como investigación, no como ruta activa del runtime. [Gate integral, run 48425327853](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48425327853).

### Evidencia que conservamos, sin inflarla

| Experimento | Resultado registrado | Qué demuestra y qué no |
|---|---:|---|
| Q4_K × Q8_K escalar vs AVX2/VNNI Ronin | 6,62× / 6,89× | Frente al oráculo escalar de Ronin, no frente al kernel x86 optimizado de upstream. |
| Microkernel de cuatro filas y activación compartida | **12,5% menos latencia mediana** que cuatro llamadas de fila independientes | Microbenchmark en caché caliente; victoria a nivel de kernel, no del modelo completo. |
| Kernel Q4_K V8 con escalas preparadas sobre pesos Qwen3.5 reales | **1,042×–1,121×** frente a upstream x86; mediana **1,074×** en nueve comparaciones | Tres runners, paridad con la referencia en 10.000 bloques y error absoluto máximo ~2e-6. Usa activaciones Q8_K deterministas sintéticas y un sidecar de 1.474.560 bytes por tensor probado (11,11% del original); preparación de 0,81–1,11 ms. Es nuestra victoria medida más clara frente al kernel upstream, pero no una mejora de velocidad del modelo completo. [Run 48422329821](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48422329821). |
| Antiguo block-dot de Ronin frente a upstream x86 | Ronin fue 2,25–2,89× más lento | Implementación descartada; no es el kernel V8. |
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
- [Roadmap nativo archivado](docs/ROADMAP_NATIVE_ARCHIVE_2026-12-09.md)
- [Arquitectura nativa archivada](docs/ARCHITECTURE_NATIVE_ARCHIVE_2026-12-09.md)

### Licencias

La revisión fijada de llama.cpp tiene licencia MIT. Al copiar archivos se conservan los avisos de copyright y licencia MIT de ggml; el código original de Ronin conserva sus avisos, y las dependencias y pesos tienen licencias independientes.
