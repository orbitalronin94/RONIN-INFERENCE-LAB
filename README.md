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
- Model pin: `ggml-org/Qwen3.5-4B-GGUF`, revision `main` (verified file SHA pin), SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e2e0c0953ef8254a89c14`.
- The pinned upstream branch import is prepared as a manual workflow; it has **not** yet been run. Ronin uses SHA-256 Git object IDs, so the import rewrites upstream's SHA-1 history while preserving its commit graph and source tree.
- T05 `-fomit-frame-pointer` had one positive paired full-model run (+7.79% decode, +2.65% prefill, −6.23% median wall), but a later three-pair repeat was mixed and did not confirm a repeatable gain (geometric-mean decode −0.28%; wall deltas −1.65%, −0.75%, +5.20%). It is an unconfirmed build-profile hypothesis, not an established win. See [T05 evidence](docs/T05_FRAME_POINTER_OMISSION_2026-12-10.md).

### A real Ronin kernel win — and the honest boundary

**Ronin V8 scale-only Q4_K kernel beat the pinned upstream x86 Q4_K kernel in every one of nine interleaved real-weight tensor comparisons across three runners: 1.042×–1.121× throughput, 1.074× median (+7.4%).** It passed 10,000-block reference parity with maximum absolute error around 2e-6.

The trick is simple: Q4_K weights store small scale/min values in packed form. V8 prepares a compact sidecar with those scales unpacked, so the inner dot-product loop does less repeated bit extraction. The sidecar measured 1,474,560 bytes per tested tensor (11.11% of source size); preparation took 0.81–1.11 ms. The tested Q8_K activations were deterministic synthetic inputs, not activations captured from live model inference.

**The full-model gate matters more:** on the 50-prompt Qwen3.5-4B A/B, V8 was effectively neutral/slightly worse overall (wall speed factor 1.0039× in the recorded ratio convention, decode 1.0034×, prefill 0.9984×, TTFT 0.9863×) and increased peak RSS by 37.8 MiB. It is therefore **not enabled in the production inference path**. We celebrate the kernel result as a genuine engineering milestone, not as a 7.4% model speedup. [Kernel tournament](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48422329821) · [full-model gate](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48425327853).

The four-row shared-activation microkernel also measured **12.5% lower hot-cache median latency** than four independent row calls, but it has not passed the upstream scheduler ABI and full-model gates. The old block-dot prototype was 2.25–2.89× slower than upstream and was rejected. The current AVX-512 VNNI row prototype was about 2.5× slower and was also rejected.

### Evidence we keep—without overclaiming

| Experiment | Recorded result | What it does and does not prove |
|---|---:|---|
| Q4_K × Q8_K scalar vs Ronin AVX2/VNNI | 6.62× / 6.89× | Against Ronin's scalar oracle, not upstream's optimized x86 kernel. |
| Ronin V8 scale-only Q4_K on real Qwen3.5 weights | **1.042×–1.121× vs upstream; 1.074× median (+7.4%)** | Nine interleaved tensor comparisons across three runners; 10,000-block parity; synthetic deterministic Q8_K activations; no full-model speedup. See kernel section above. |
| Four-row shared-activation microkernel | 12.5% lower hot-cache median latency | Four independent row calls vs one four-row prototype; not yet integrated through upstream scheduler ABI or proven on the full model. |
| Earlier same-host Q4_K projection vs upstream x86 | Ronin was 2.25–2.89× slower | A reason to reject the old block-dot route as a replacement. |
| Prepared full-row GEMV on one real Qwen3.5 tensor | 1.046–1.138× vs upstream x86 in the recorded three-runner comparison | Single layer, synthetic Q8_K activations, with preparation and extra-memory cost; not full-model throughput. |
| Pinned llama.cpp Qwen3.5-4B full-model baseline | 21.97 prompt tok/s; 9.40 decode tok/s in llama-bench | Historical external baseline only. |
| Native Qwen3.5 decode tournament, best VNNI/4t | 3.06 tok/s vs llama.cpp 10.14 tok/s (0.302×) | Paired 72-token decode harness; native implementation loses badly and is rejected as the production path. This is not a test of the new upstream-integrated VNNI patch. |
| T05 `-fomit-frame-pointer`, Qwen3.5-4B Q4_K_M full-model holdout | One run: decode +7.79%, prefill +2.65%, wall −6.23%; three-pair repeat inconclusive | Geometric-mean decode −0.28%; paired wall deltas −1.65%, −0.75%, +5.20%. Not a confirmed win. [Run 48547271814](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48547271814). |

### Rules

- One model, one hypothesis and one candidate patch at a time.
- Manual benchmark workflows only while the architecture settles; no automatic tournament loops.
- Same model bytes, CPU, build flags, thread count, context, prompt order and sampling settings for A/B.
- Require tensor/logit or generated-token correctness, full-model prefill/decode, TTFT, p50/p95 latency and peak RSS.
- Include cold preparation, cached-memory overhead and load time.
- Keep upstream's implementation as the control and fallback.
- If a patch does not improve the complete workload, remove it or redesign it.

### Path from kernels to an independent Ronin engine

1. **Win inside llama.cpp:** keep upstream's loader, graph, scheduler, model support and server. Develop Ronin kernels/ops behind existing GGML contracts; keep upstream as fallback. Each patch must pass numeric tests and repeated complete-model A/B.
2. **Build a small Ronin optimization layer:** own the CPU kernel registry, shape/ISA dispatch, quantization helpers, workspace policies and profiling hooks. Do not fork the model graph or loader yet.
3. **Own the hot execution backend:** once several Ronin kernels are stable winners, isolate a backend interface for tensor storage/views, op planning, workspaces, thread scheduling and kernel dispatch. Replace one backend component at a time while the upstream model graph still drives inference.
4. **Replace runtime subsystems incrementally:** move scheduler, graph execution, memory planner and eventually GGUF/model loading into Ronin modules only when each replacement passes compatibility, correctness, memory-safety and full-model performance gates.
5. **Independent Ronin engine:** remove the upstream runtime dependency only when Ronin can load and run the target model end-to-end, match reference outputs within declared tolerances, beat the pinned upstream baseline on repeated full-model tests, and preserve a safe fallback during transition.

The sequence is deliberate: **kernel → operation → backend → scheduler/graph → loader/runtime → independent engine.** We do not rewrite everything at once, and a kernel microbenchmark never counts as an engine win.

### Architecture and roadmap

- [Upstream-first architecture](docs/ARCHITECTURE.md)
- [Roadmap 3.0 — upstream-first](docs/ROADMAP.md)
- [Upstream base strategy](docs/UPSTREAM_BASE_STRATEGY.md)
- [Q4_K upstream kernel integration audit](docs/UPSTREAM_KERNEL_AUDIT_2026-12-09.md)
- [Native Qwen3.5 tournament defeat and profile](docs/QWEN35_NATIVE_DECODE_TOURNAMENT_2026-12-09.md)
- [Manual upstream branch bootstrap workflow](.github/workflows/bootstrap-upstream-base.yml)
- [Paired upstream Q4_K VNNI experiment](.github/workflows/benchmark-upstream-q4k-vnni.yml)
- [Q4_K tiled-path isolation experiment](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/blob/research/tiled-q4k-path-ab/docs/Q4K_TILED_PATH_AB_2026-12-11.md) · [workflow](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/blob/research/tiled-q4k-path-ab/.github/workflows/q4k-tiled-path-ab.yml)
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

### Una victoria real de kernel Ronin — y su límite honesto

**El kernel Ronin V8 scale-only Q4_K superó al kernel Q4_K x86 de upstream en las nueve comparaciones intercaladas con pesos reales, repartidas entre tres runners: 1,042×–1,121× de throughput, mediana 1,074× (+7,4%).** Superó la prueba de paridad de 10.000 bloques con un error absoluto máximo cercano a 2e-6.

La idea es sencilla: los pesos Q4_K guardan escalas y mínimos empaquetados. V8 prepara un sidecar compacto con las escalas desempaquetadas, así el bucle interno del producto escalar evita repetir parte de la extracción de bits. El sidecar medido fue de 1.474.560 bytes por tensor probado (11,11% del tamaño original); prepararlo costó 0,81–1,11 ms. Las activaciones Q8_K usadas fueron sintéticas y deterministas, no activaciones capturadas durante una inferencia real.

**Pero manda la prueba integral:** en el A/B de 50 prompts de Qwen3.5-4B, V8 quedó prácticamente plano/ligeramente peor (factor de velocidad total 1,0039× según la convención del informe, decode 1,0034×, prefill 0,9984×, TTFT 0,9863×) y elevó el RSS máximo 37,8 MiB. Por tanto, **no está activado en la ruta de inferencia de producción**. Es un hito real de ingeniería de kernel, no una mejora del 7,4% en la velocidad del modelo. [Torneo de kernels](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48422329821) · [gate de modelo completo](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48425327853).

El microkernel de cuatro filas y activación compartida también midió **un 12,5% menos de latencia mediana en caché caliente** que cuatro llamadas de fila independientes, pero aún no ha superado los gates de ABI del scheduler upstream e inferencia completa. El antiguo block-dot fue entre 2,25 y 2,89 veces más lento que upstream y se descartó. El prototipo AVX-512 VNNI actual fue aproximadamente 2,5 veces más lento y también se descartó.

### Evidencia que conservamos, sin inflarla

| Experimento | Resultado registrado | Qué demuestra y qué no |
|---|---:|---|
| Q4_K × Q8_K escalar vs AVX2/VNNI Ronin | 6,62× / 6,89× | Frente al oráculo escalar de Ronin, no frente al kernel x86 optimizado de upstream. |
| Kernel Ronin V8 scale-only Q4_K con pesos Qwen3.5 reales | **1,042×–1,121× frente a upstream; mediana 1,074× (+7,4%)** | Nueve comparaciones intercaladas en tres runners; paridad de 10.000 bloques; activaciones Q8_K sintéticas y deterministas; sin mejora integral demostrada. Véase la sección de kernel. |
| Microkernel de cuatro filas y activación compartida | 12,5% menos latencia mediana en caché caliente | Cuatro llamadas de fila frente al prototipo de cuatro filas; aún sin integrar mediante el ABI del scheduler upstream ni validar en modelo completo. |
| Comparación anterior Q4_K contra upstream x86 en el mismo host | Ronin fue 2,25–2,89× más lento | Motivo para descartar el antiguo camino block-dot como sustituto. |
| GEMV full-row preparado en un tensor Qwen3.5 real | 1,046–1,138× frente a upstream x86 en la comparación registrada de tres runners | Una capa, activaciones Q8_K sintéticas y coste de preparación/memoria; no es throughput integral. |
| Baseline de llama.cpp con Qwen3.5-4B completo | 21,97 tok/s de prompt; 9,40 tok/s de decode en llama-bench | Solo baseline externo histórico. |
| Torneo de decode nativo Qwen3.5, mejor VNNI/4h | 3,06 tok/s frente a 10,14 tok/s de llama.cpp (0,302×) | Harness pareado de 72 tokens; la implementación nativa pierde claramente y se descarta como ruta de producción. No es una prueba del nuevo VNNI integrado en upstream. |
| T05 `-fomit-frame-pointer`, holdout Qwen3.5-4B Q4_K_M completo | Una ejecución: decode +7,79%, prefill +2,65%, tiempo −6,23%; repetición de tres parejas no concluyente | Cambio geométrico de decode −0,28%; deltas de tiempo total −1,65%, −0,75%, +5,20%. No es una victoria confirmada. [Run 48547271814](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48547271814). |

### Reglas

- Un modelo, una hipótesis y un parche candidato cada vez.
- Workflows de benchmark solo manuales mientras se estabiliza la arquitectura; nada de torneos automáticos.
- Mismos bytes del modelo, CPU, flags, hilos, contexto, orden de prompts y sampling en A/B.
- Exigir corrección de tensores/logits o tokens generados, prefill/decode integral, TTFT, latencia p50/p95 y RSS máximo.
- Contabilizar preparación en frío, memoria adicional y tiempo de carga.
- Mantener la implementación upstream como control y fallback.
- Si un parche no mejora la carga completa, se retira o se rediseña.

### Camino desde los kernels hasta un motor Ronin independiente

1. **Ganar dentro de llama.cpp:** conservar carga, grafo, scheduler, soporte de modelos y servidor upstream. Desarrollar kernels/operaciones Ronin respetando los contratos GGML y mantener upstream como fallback. Cada parche debe superar pruebas numéricas y A/B repetidos de modelo completo.
2. **Crear una capa pequeña de optimización Ronin:** controlar nuestro registro de kernels CPU, dispatch por forma/ISA, helpers de cuantización, políticas de workspace e instrumentación. Todavía no bifurcar el grafo ni el loader.
3. **Adueñarnos del backend caliente:** cuando varios kernels Ronin sean ganadores estables, aislar una interfaz de backend para almacenamiento/vistas de tensores, planificación de operaciones, workspaces, scheduler de hilos y dispatch. Sustituir un componente cada vez, manteniendo el grafo de modelos upstream como conductor.
4. **Reemplazar subsistemas gradualmente:** trasladar scheduler, ejecución del grafo, planificador de memoria y, más adelante, carga GGUF/modelos a módulos Ronin solo cuando cada sustitución supere compatibilidad, corrección, seguridad de memoria y rendimiento integral.
5. **Motor Ronin independiente:** retirar la dependencia del runtime upstream únicamente cuando Ronin cargue y ejecute el modelo completo, iguale las salidas de referencia dentro de tolerancias declaradas, supere de forma repetida la baseline integral upstream y mantenga un fallback seguro durante la transición.

La secuencia es deliberada: **kernel → operación → backend → scheduler/grafo → loader/runtime → motor independiente**. No reescribimos todo a la vez y un microbenchmark de kernel nunca cuenta como victoria del motor.

### Arquitectura y roadmap

- [Arquitectura upstream-first](docs/ARCHITECTURE.md)
- [Roadmap 3.0 — upstream-first](docs/ROADMAP.md)
- [Estrategia de base upstream](docs/UPSTREAM_BASE_STRATEGY.md)
- [Auditoría de integración del kernel Q4_K](docs/UPSTREAM_KERNEL_AUDIT_2026-12-09.md)
- [Derrota y perfil del torneo nativo Qwen3.5](docs/QWEN35_NATIVE_DECODE_TOURNAMENT_2026-12-09.md)
- [Workflow manual para importar la base upstream](.github/workflows/bootstrap-upstream-base.yml)
- [Experimento pareado VNNI Q4_K sobre upstream](.github/workflows/benchmark-upstream-q4k-vnni.yml)
- [Experimento de aislamiento de la ruta tiled Q4_K](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/blob/research/tiled-q4k-path-ab/docs/Q4K_TILED_PATH_AB_2026-12-11.md) · [workflow](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/blob/research/tiled-q4k-path-ab/.github/workflows/q4k-tiled-path-ab.yml)
- [Roadmap nativo archivado](docs/ROADMAP_NATIVE_ARCHIVE_2026-12-09.md)
- [Arquitectura nativa archivada](docs/ARCHITECTURE_NATIVE_ARCHIVE_2026-12-09.md)

### Licencias

La revisión fijada de llama.cpp tiene licencia MIT. Al copiar archivos se conservan los avisos de copyright y licencia MIT de ggml; el código original de Ronin conserva sus avisos, y las dependencias y pesos tienen licencias independientes.


### 16 December 2026 — latest evidence and merge policy

We now use a **smallest-repeatable-win policy**: a candidate does not need to reach a +5% threshold. Any positive improvement against the pinned `main`/upstream control is eligible for merge when the same workload, hardware, model bytes and build conditions are used, correctness/parity is preserved, and the gain survives independent paired repetitions. Report decode, prefill, TTFT, wall time and peak RSS separately. A gain in one metric must not conceal a regression in another; borderline/noisy results remain provisional until repeated. Keep the patch isolated and retain an easy fallback.

Recent results:

- **H28 direct MUL_MAT output path:** ten interleaved full-model pairs across two runs, exact response parity and 50/50 successful prompts per arm. Aggregate decode geometric-mean gain is about **+0.25%**, prefill about **+0.13%**, while time is about **0.13% slower**. This is a correctness-preserving cleanup, not yet a demonstrated overall speed win.
- **H28 + T05 combined full-model test:** first three-pair run measured decode **+0.20%**, prefill **−0.81%**, TTFT **−0.73%**, wall **+0.12%**; exact parity 3/3 pairs and 50/50 successful prompts per arm. Effectively neutral. A second clean run is in progress; do not treat it as evidence until it completes and its artifact is checked.
- **Prepared full-row Q4_K GEMV:** the real-weight single-layer benchmark beat pinned upstream x86 by **1.080×, 1.046× and 1.048×** on three CPU runners over 21 interleaved repetitions, with reference parity. This is a genuine kernel/layer result, not a full-model tokens/s gain. The benchmark's prepared-scale path is not yet the production Qwen3.5 projection path; integration must account for model-lifetime preparation, memory overhead and full-model parity/performance.
- **Q4_K tiled-path experiment:** encouraging timing deltas were observed, but exact generated-response equality was only 27/50 prompts. It is not a validated quality-preserving speedup and must not be presented as one.

The README and benchmark reports distinguish kernel/layer wins from complete-model wins. A positive full-model result can qualify even below 1%; the acceptance threshold is repeatability plus correctness, not an arbitrary percentage. All comparisons must publish the actual paired deltas and their variance.

### 16 de diciembre de 2026 — evidencia reciente y política de merge

Aplicamos una política de **victoria pequeña pero reproducible**: no exigimos llegar al +5%. Una mejora positiva frente al control fijado de `main`/upstream puede entrar si conserva las mismas condiciones de carga, hardware, bytes del modelo y compilación, mantiene la corrección/paridad y sobrevive a repeticiones A/B independientes. Publicamos por separado decode, prefill, TTFT, tiempo total y RSS máximo. Una mejora en una métrica no puede ocultar una regresión en otra; los resultados marginales o ruidosos siguen siendo provisionales hasta repetirlos. El parche debe permanecer aislado y tener fallback sencillo.

Resultados recientes:

- **H28, ruta directa de salida MUL_MAT:** diez parejas intercaladas de modelo completo en dos ejecuciones, paridad exacta y 50/50 prompts correctos por brazo. Ganancia geométrica agregada de decode de aproximadamente **+0,25%**, prefill **+0,13%**, pero el tiempo total fue aproximadamente **0,13% más lento**. Es una limpieza que conserva resultados, todavía no una mejora global demostrada.
- **Prueba integral combinada H28 + T05:** la primera ejecución de tres parejas midió decode **+0,20%**, prefill **−0,81%**, TTFT **−0,73%** y tiempo total **+0,12%**; paridad exacta en 3/3 parejas y 50/50 prompts correctos por brazo. Resultado prácticamente neutro. Hay una segunda ejecución limpia en curso; no se contará como evidencia hasta que termine y se inspeccione su artifact.
- **GEMV Q4_K full-row preparado:** el benchmark de una capa con pesos reales superó al upstream x86 fijado por **1,080×, 1,046× y 1,048×** en tres runners CPU, con 21 repeticiones intercaladas y paridad de referencia. Es un resultado real de kernel/capa, no una mejora de tokens/s del modelo completo. La ruta de escalas preparadas del benchmark aún no es la ruta de proyección de producción de Qwen3.5; su integración debe contabilizar preparación durante la vida del modelo, memoria adicional y paridad/rendimiento integral.
- **Experimento de ruta tiled Q4_K:** se observaron deltas de tiempo prometedores, pero la igualdad exacta de respuestas generadas fue solo de 27/50 prompts. No es una aceleración validada que preserve calidad y no debe presentarse como tal.

El README y los informes separan las victorias de kernel/capa de las victorias de modelo completo. Un resultado integral positivo puede ser válido aunque sea inferior al 1%; el criterio de aceptación es la reproducibilidad y la corrección, no un porcentaje arbitrario. Todas las comparaciones deben publicar los deltas pareados reales y su variabilidad.


### 17 December 2026 — Ronin native Q4_K AVX2 diagnostic

The separate Rust engine branch now has a validated AVX2 Q4_K block candidate. On a real Qwen3.5-4B Q4_K_M token-embedding row, a same-runner alternating harness (21 paired repetitions; 2,000 iterations per arm/repetition) measured Ronin at **113.095 ns**, pinned GGML generic at **293.555 ns**, and pinned GGML optimized dispatch at **65.656 ns**. Output absolute error was **8.94e-8** and parity passed. That is **2.596× faster than the generic diagnostic**, but only **0.581× the optimized GGML dispatch**—Ronin remains about 1.72× slower than the production optimized kernel.

This is a **kernel-only, real-weight result**, not full-model throughput and not a win over llama.cpp. The Rust branch CI passed 12 tests and Clippy with warnings denied, including 4,096 randomized AVX2/scalar differential blocks. The independent Ronin engine still lacks the complete Qwen3.5 tokenizer, hybrid attention/Gated DeltaNet graph, recurrent state, output head and generation loop. No end-to-end speedup is claimed. [Paired real-model audit](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50026638987) · [Rust CI](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/50026639103) · [Engine implementation notes](engine/README.md).
