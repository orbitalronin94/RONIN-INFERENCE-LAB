# RoninCPU — Roadmap 3.0: upstream-first / basado en upstream

**Versión:** 3.0 · **Fecha:** 2026-12-09 · **Estado:** cambio de arquitectura en curso

[English](#english) · [Castellano](#castellano)

## English

### Mission

Make a CPU inference engine faster by starting from a mature engine that already executes real models. The new strategy is **upstream-first, not rewrite-first**: use `ggml-org/llama.cpp` as the codebase and execution engine, then keep the smallest set of Ronin changes that demonstrably improve complete-model inference.

Ronin is no longer trying to recreate every runtime subsystem before it can compete. It will inherit the loader, tokenizer, graph, model implementations, cache, scheduler, sampler, CLI/server and diagnostics. Engineering effort goes to profiling, reducing overhead and improving proven CPU hot paths.

### Why the roadmap changed

The native Ronin track produced useful engineering assets:
- Qwen3.5-4B Q4_K_M model inspection and a zero-copy mmap tensor registry;
- a full 32-layer hybrid forward path (24 Gated DeltaNet recurrent blocks and 8 full-attention/GQA blocks);
- tokenizer-driven prompt processing and a short greedy decode probe whose tested top-1 token IDs matched the pinned reference;
- validated Q4_K kernels, real-GGUF projection experiments and memory/preparation measurements.

But these results do **not** yet establish a usable, faster runtime. The latest recorded text probe reports logits MAE around 0.06; top-1 agreement on a small probe is not numerical parity. No accepted 50-prompt, end-to-end RoninCPU throughput win exists. Earlier same-host synthetic projection evidence also showed the then-current Ronin block-dot path 2.25–2.89× slower than upstream GGML x86. That is a decisive signal to stop maintaining a parallel engine and move the work into upstream's actual execution path.

The native implementation and its results are preserved as research material, not discarded or misrepresented as a performance win. The former roadmap is archived at [ROADMAP_NATIVE_ARCHIVE_2026-12-09.md](ROADMAP_NATIVE_ARCHIVE_2026-12-09.md).

### Codebase decision

- **Base repository:** `https://github.com/ggml-org/llama.cpp`
- **Initial reproducibility pin:** `756aea708a097e27c1aa437c4f1a2059c592ab8a`
- **Pin date:** 2026-12-09
- **Initial target:** Qwen3.5-4B Q4_K_M.
- **Integration model:** a Ronin-maintained fork/branch based on upstream, not a second standalone runtime and not a wrapper which calls a separate installed llama.cpp executable.

The pin is the starting control revision, not an assertion that it is permanently the fastest revision. Rebase/update decisions require a fresh pristine baseline.

### Inherit from upstream

Keep upstream's mature implementation unless evidence proves it is a bottleneck:
- GGUF loading, mmap, tensor metadata and quantized storage;
- tokenizer, vocabulary, BPE and chat templates;
- model architecture implementations and execution-graph construction;
- attention, GQA, recurrent-state handling, KV cache and context lifecycle;
- CPU feature detection, quantization formats and safe kernel dispatch;
- batching, scheduling, sampling, grammar handling and stop conditions;
- CLI/server, metrics, logging and diagnostics;
- test infrastructure and compatibility with upstream model support.

Do not rewrite these subsystems in Ronin. Do not fork individual components into a second implementation without a measured reason.

### Keep from Ronin

Retain a candidate only if it can be integrated cleanly into upstream interfaces and beats the actual upstream implementation:
- Q4_K × Q8_K scalar/SIMD experiments and their independent oracle;
- full-row Q4_K GEMV and activation reuse;
- direct mmap preparation or prepared-weight caching where the complete cold-plus-warm cost is beneficial;
- CPU/shape-aware dispatch where it outperforms upstream on real projection workloads;
- minimal build/runtime defaults for the target CPU envelope.

The old Ronin GGUF reader, model registry and Qwen3.5 session remain useful as independent test oracles and research references. They are not the production loading/runtime path.

### From optimized upstream to an independent Ronin engine

The long-term destination is a Ronin-owned CPU runtime, but it is reached by replacing proven pieces—not by restarting the project as a blank rewrite.

1. **Kernel layer inside GGML:** write Ronin-owned scalar/SIMD kernels and fused operations behind existing GGML contracts. Preserve upstream implementations as fallbacks. Validate numerical parity, ISA dispatch and complete-model A/B.
2. **Operation layer:** own selected hot operations (MUL_MAT, quantize/dequantize, normalization, recurrent kernels) and their shape-aware dispatch. Instrument which implementation actually executes; never assume a kernel is active merely because it compiles.
3. **Ronin CPU backend:** introduce a narrow backend boundary for tensor views/storage, workspaces, task partitioning, thread-pool scheduling and kernel registration. Keep upstream graph construction and model definitions while this backend matures.
4. **Ronin graph/runtime services:** replace graph execution, memory planning, KV/recurrent-state management and scheduler one subsystem at a time. Each replacement must pass upstream differential tests, sanitizers, model compatibility and full-model performance gates.
5. **Independent model/runtime stack:** only after the backend and graph are stable, replace GGUF/model loading, tokenizer integration, sampling and server lifecycle. The final gate is a complete model run without the upstream runtime, with reference-quality outputs and repeatable speed wins over the pinned upstream baseline.

**Sequence:** kernel → operation → backend → graph/scheduler/memory → model loader/runtime → independent engine. Ronin's identity is not a fork forever; upstream is the proving ground and compatibility reference while we earn each replacement.

### Milestones and acceptance gates

### Eight-hour execution envelope

The current work block has an **8-hour hard budget**. Order of work:
1. Reconcile benchmark reproducibility first: investigate why the earlier standalone baseline reported 33.96 tok/s prefill while the paired A/B baseline reported about 21.05 tok/s on a runner identified as the same EPYC 9V74 family. Do not mix these measurements or claim a speed ratio across them.
2. Keep the pinned upstream SHA, model hash, build flags, benchmark arguments, thread settings and runner environment fixed; add a baseline calibration run before each tournament batch.
3. Run every isolated hypothesis directly against the complete model from the same pristine SHA. No tensor/projection microbenchmark is used to filter, rank or promote candidates.
4. Run paired/interleaved full-model A/B for every hypothesis, charging preparation, cache, load and cold-start costs.
5. Combine only individually winning candidates; re-run the full-model gate for each combination.
6. Run correctness/sanitizer checks, publish raw artifacts and merge only a repeatable speed winner.

The budget is not a reason to skip a gate or force a merge. If a candidate does not produce a repeatable net speed increase within the block, leave llama.cpp unchanged and report the blocker.

### T05 build-profile hypothesis — not a confirmed win (2026-12-10)

One paired full-model run for `-fomit-frame-pointer` was positive (+7.79% decode, +2.65% prefill, −6.23% median wall). The later three-pair repeat was mixed: geometric-mean decode change −0.28%; paired wall deltas −1.65%, −0.75% and +5.20%. T05 is therefore unconfirmed and must not be presented as a stable optimization. Keep it isolated from other compiler changes. Full evidence: [T05 report](T05_FRAME_POINTER_OMISSION_2026-12-10.md).

### Non-negotiable speed-only rule

A code change to the maintained llama.cpp runtime is allowed only when it increases measured speed. Profiling, tests, baseline work, upstream synchronization and documentation may proceed without runtime changes. A candidate that only wins a microbenchmark is not mergeable; full-model paired A/B must show a positive, repeatable net gain after charging setup, packing, preparation, memory and cold-start. There is no arbitrary +5% floor: a stable +0.2% can qualify. Correctness/parity is mandatory, and regressions in prefill, decode, TTFT, wall time or RSS must be reported rather than hidden behind one headline metric. A statistically inconclusive result is not a win. Only individually winning candidates may be combined, and every combination must pass the same full-model gate.

**M0 — Freeze the laboratory (in progress)**
- Stop automatic push/PR benchmark tournaments and matrix fan-out.
- Audited all 12 workflow YAML files on `main`: none currently declares `push`, `pull_request`, `pull_request_target` or `schedule` triggers. Benchmark workflows are manual via `workflow_dispatch`.
- Keep benchmark workflows manual while the architecture settles.
- Preserve existing runs, logs, artifacts and historical measurements.
- One active run already started before the trigger changes may continue; trigger changes do not terminate a running GitHub Actions job.
- The completed native Qwen3.5 10-way tournament produced no win: best VNNI/4-thread result 3.06 tok/s versus llama.cpp 10.14 tok/s (0.302×). The custom native runtime is rejected as the production path; see [the measured report](QWEN35_NATIVE_DECODE_TOURNAMENT_2026-12-09.md).
- No recurring or self-triggering benchmark loops.

**M1 — Establish the upstream control build**
- Run the manual-only `.github/workflows/bootstrap-upstream-base.yml` to import the complete pinned upstream history into `ronin-upstream-base`. Ronin's repository uses SHA-256 object IDs while upstream uses SHA-1, so the import rewrites Git object IDs with fast-export/fast-import while preserving the complete commit graph, trees and file contents.
- Record both the original upstream SHA-1 pin `756aea708a097e27c1aa437c4f1a2059c592ab8a` and the translated 64-character Ronin SHA-256 branch head. Do not compare these IDs for equality. The workflow refuses to overwrite a different existing branch.
- Build the normal CPU CLI/server using a fixed Release profile.
- Record compiler, flags, CPU model, available ISA, logical/physical cores, memory and exact upstream SHA.
- Confirm that the pinned source supports the target Qwen3.5-4B GGUF and its tokenizer/template path.
- Keep this build pristine and immutable for the paired experiment.
- **Exit:** reproducible build and a successful baseline prompt/decode on the target artifact.

**M2 — Lock the full-model baseline**
- Model: `ggml-org/Qwen3.5-4B-GGUF`, revision `8d43d97`, file `Qwen3.5-4B-Q4_K_M.gguf`.
- Model SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e2e0c0953ef8254a89c14`.
- First clean baseline completed: [run 48414330093](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48414330093), [report](../benchmarks/results/2026-12-09-qwen35-4b-cpu-baseline-v2.md).
- Runner AMD EPYC 9V45, 4 threads. `llama-bench`: prefill **56.039 tok/s**, decode **11.881 tok/s**. 50/50 prompts completed, zero failed; 8 reached the 256-token cap. Median TTFT 1.043 s, p90 1.253 s, peak child RSS 11.46 GiB.
- Keep identical build flags, context, prompt order, output cap, sampling settings and model bytes for both variants. Run the persistent 50-prompt holdout, not just `llama-bench`.
- Record load time, prefill tok/s, decode tok/s, TTFT, per-prompt latency, p50/p95, peak RSS, generated token IDs and failures. Quality remains unscored until blind/human review.
- Second clean repeat completed: [run 48417911168](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48417911168), AMD EPYC 7763, prefill 22.005 tok/s, decode 9.331 tok/s, 50/50 prompts, 9 truncated, 0 failed. Run 1 was EPYC 9V45 at 56.039/11.881 tok/s. The CPUs differ materially; keep per-CPU baselines and never average them. See [repeat report](../benchmarks/results/2026-12-09-qwen35-4b-cpu-baseline-repeats.md). **Exit:** three independent pristine runs with raw artifacts and CPU-stratified baseline; one more repeat remains.

**M3 — Promote only a speed-winning Ronin delta**

- **V8 scale-cache is rejected for integration after the full-model gate.** The successful paired run [48425327853](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48425327853) used the pinned upstream commit, identical Qwen3.5-4B Q4_K_M bytes and a 50-prompt deterministic holdout. Median paired ratios: prefill **0.9984×**, decode **1.0034×**, full-holdout wall **1.0039×**, TTFT **0.9863×**; peak RSS increased **37.8 MiB**; exact outputs matched **50/50**. The short speed gate failed and the patch is not merge-eligible. Do not enable the V8 dispatch/cache in the maintained runtime.
- V8 did show a real microkernel signal: it beat upstream on all nine real-weight tensor comparisons across three runners, with ratios in the approximate 1.04×–1.12× range. Correction to the earlier summary: the two EPYC 7763 runs also showed gains (about 1.04×–1.09×); the tensor-level result was consistent across the three runner artifacts. However, that gain did not translate into full-model speed. Treat this as a profiling clue, not a product win.
- V7 full-copy remains rejected as a production candidate: its sidecar is much larger and performance was CPU-dependent. The AVX-512 VNNI path remains rejected (about 2.5× slower than upstream in the tested cases).
- Preserve the upstream Q4_K scheduler ABI, `nrows=1`, `nrc=1`, AVX2 kernel and generic fallback. No loader, graph or model-layer rewrite without a measured full-model bottleneck.
- The V8 experiment patch generator/workflow remain historical research assets. The V8 full-model result is a hard stop for this implementation; future Q4_K work must change the actual bottleneck or amortization model, not simply re-enable the same path.
- **Exit:** a new candidate must pass correctness and show a repeatable net full-model speed increase after setup, preparation, memory and cold-start costs. Otherwise it is not integrated.
**M4 — Controlled hypothesis tournament and winner combinations**
- Create isolated candidate patches, each derived independently from the same pinned upstream SHA; pristine upstream remains the control. No candidate inherits another candidate's changes.
- Run the bounded manual tournament on the hypotheses that have a concrete implementation rationale: prepared Q4_K full-row, activation reuse, direct mmap/preparation, cache/dispatch and CPU scheduling. **Every candidate is tested directly on the complete model.**
- Tensor/projection microbenchmarks are explicitly excluded from the decision process: they previously showed gains that vanished in full-model inference. They may be retained as debugging diagnostics only, never as a filter, ranking signal or promotion gate.
- A hypothesis is a winner only after repeatable positive paired full-model A/B evidence. Reject losers immediately; do not carry them into combinations.
- Test combinations only among individual winners, first pairwise and then larger sets only when pairwise results show promise. Re-run the same complete-model gate for every combination.
- Use paired/interleaved runs on the same runner, alternating order, minimum five measured repetitions after warmup. Keep one controlled experiment active at a time; no automatic loops or uncontrolled fan-out.
- Repeat on at least three independent runners before a general CPU claim; otherwise scope the win to the measured CPU/ISA.
- Compare prefill and decode separately, and include load/cold-start, TTFT, p50/p95, peak RSS, correctness and preparation costs.
- **Exit:** merge only the smallest set of patches that produces a repeatable net full-model speed increase without material regression. If a candidate or combination does not win, remove it.

**M5 — Simplify the product**
- Keep upstream's interface and support surface; remove duplicate Ronin runtime subsystems from the production path.
- Minimize patch count, branches, allocations, copies, dispatch layers and build complexity.
- Preserve upstream compatibility and make rebases routine.
- **Exit:** a small, reviewable Ronin patch set with a documented reason for every retained difference.

**M6 — Expand only after Qwen3.5 is proven**
- Test other current GGUF models only after the Qwen3.5 target has a clean end-to-end gate.
- Add CPU families/ISA profiles based on measured user environments, not speculative kernel matrices.
- RAG/embedding work is a separate follow-on track; do not let it distract from the first end-to-end win.

### Benchmark contract

A result is eligible for promotion only when the report includes:
1. exact upstream SHA and Ronin patch commit;
2. exact model revision, filename and SHA-256;
3. CPU, ISA, compiler, flags, threads and memory;
4. same prompt corpus, order, context, sampling parameters and generation cap;
5. exact generated-token agreement and failure counts on the full-model holdout;
6. model load, cold preparation, cache creation, allocations and memory overhead;
7. paired full-model end-to-end wall time, per-prompt latency, prefill/decode, TTFT, p50/p95 and peak RSS;
8. raw artifacts and at least five interleaved repetitions after warmup.

Microkernel and projection speed ratios are not part of the acceptance evidence. The product is the complete model: a candidate that does not make the complete workload faster is rejected, regardless of any local kernel result.

### License and upstream hygiene

The selected upstream revision is MIT-licensed. Preserve the ggml authors' copyright and MIT notice for copied upstream files. Keep Ronin-authored code's notices, track any third-party components separately, and do not assume that model weights inherit the code license. Every imported or modified upstream file must remain traceable to its source revision.

---

### Baseline calibration (2026-12-10)

A manual-only workflow now exists at `.github/workflows/benchmark-upstream-fullmodel-baseline-calibration.yml`. It builds pristine pinned upstream and runs five independent complete 50-prompt holdouts. Each run performs three in-process warmup prompts after loading the resident model, then measures all 50 prompts. The workflow skips `llama-bench` and all tensor/projection microbenchmarks. Its purpose is to quantify runner/run-to-run variance and establish a clean baseline before the next candidate. GitHub Actions recognizes it as active; it has **not** yet been dispatched, so there are no new calibration measurements to report.

## Castellano

### Misión

Hacer que un motor de inferencia CPU sea más rápido partiendo de un motor maduro que ya ejecuta modelos reales. La estrategia pasa a ser **upstream primero, reescritura después —y solo si hace falta—**: usar `ggml-org/llama.cpp` como base de código y motor de ejecución, y conservar únicamente los cambios Ronin que mejoren de forma demostrable la inferencia de modelo completo.

Ronin deja de intentar reconstruir todos los subsistemas antes de competir. Heredamos carga, tokenizer, grafo, arquitecturas, cachés, scheduler, sampler, CLI/servidor y diagnóstico. El trabajo propio se concentra en medir, quitar trabajo innecesario y optimizar rutas calientes CPU que hayan demostrado ser cuellos de botella.

### Por qué cambia el roadmap

La vía nativa ha dejado activos valiosos:
- inspección del GGUF real Qwen3.5-4B Q4_K_M y registro de tensores mmap sin copia;
- forward completo de las 32 capas híbridas (24 bloques recurrentes Gated DeltaNet y 8 de atención completa/GQA);
- procesamiento de prompt con tokenizer y una prueba breve de generación greedy cuyos IDs top-1 probados coincidieron con la referencia fijada;
- kernels Q4_K validados, experimentos con proyecciones GGUF reales y mediciones de preparación/memoria.

Pero eso **no** demuestra todavía un runtime utilizable más rápido. La última prueba de texto registra un MAE de logits cercano a 0,06; coincidir en top-1 durante una prueba pequeña no equivale a paridad numérica. No existe aún una victoria aceptada de throughput integral RoninCPU sobre llama.cpp en el holdout de 50 preguntas. Además, una comparación sintética anterior en el mismo host mostró que el camino Ronin de producto por bloques era entre 2,25 y 2,89 veces más lento que GGML x86 de upstream. La señal es clara: dejemos de mantener un motor paralelo e integremos las mejoras dentro del camino real de ejecución de upstream.

La implementación nativa y sus resultados se conservan como material de investigación; no se borran ni se presentan como una victoria de rendimiento. El roadmap anterior está archivado en [ROADMAP_NATIVE_ARCHIVE_2026-12-09.md](ROADMAP_NATIVE_ARCHIVE_2026-12-09.md).

### Decisión sobre la base de código

- **Repositorio base:** `https://github.com/ggml-org/llama.cpp`
- **Primer commit fijado:** `756aea708a097e27c1aa437c4f1a2059c592ab8a`
- **Fecha del commit fijado:** 2026-12-09
- **Primer objetivo:** Qwen3.5-4B Q4_K_M.
- **Modelo de integración:** una rama/fork mantenido por Ronin que parte de upstream; no un segundo runtime autónomo ni un wrapper que invoque un ejecutable llama.cpp instalado por separado.

El commit fijado es el control inicial para reproducibilidad, no una afirmación de que seguirá siendo la revisión upstream más rápida. Cada actualización requiere medir de nuevo una compilación upstream limpia.

### Qué heredamos de upstream

Conservamos la implementación madura salvo que las mediciones demuestren que es el cuello de botella:
- carga GGUF, mmap, metadatos de tensores y almacenamiento cuantizado;
- tokenizer, vocabulario, BPE y plantillas de chat;
- implementaciones de arquitecturas y construcción del grafo;
- atención, GQA, estado recurrente, KV cache y ciclo de vida del contexto;
- detección de capacidades CPU, formatos de cuantización y dispatch seguro;
- batching, planificación, sampling, gramáticas y condiciones de parada;
- CLI/servidor, métricas, logging y diagnóstico;
- infraestructura de pruebas y compatibilidad con los modelos soportados por upstream.

No reescribimos esos subsistemas en Ronin. No mantenemos componentes paralelos sin una razón medida.

### Qué conservamos de Ronin

Un candidato solo se mantiene si se integra limpiamente en las interfaces upstream y supera a la implementación real de upstream:
- experimentos Q4_K × Q8_K, rutas SIMD y oráculo escalar independiente;
- GEMV Q4_K full-row y reutilización de activaciones;
- preparación directa desde mmap o caché de pesos preparados cuando compense el coste completo de frío + caliente;
- dispatch según CPU/forma cuando supere a upstream en proyecciones reales;
- defaults pequeños de compilación/runtime para el objetivo CPU.

El lector GGUF, el registro de modelos y la sesión Qwen3.5 nativos siguen siendo útiles como oráculos independientes y referencias de investigación. No serán el camino de carga y ejecución de producción.

### De upstream optimizado a un motor Ronin independiente

El destino a largo plazo es un runtime CPU propiedad de Ronin, pero llegaremos sustituyendo piezas demostradas, no reiniciando el proyecto con una reescritura desde cero.

1. **Capa de kernels dentro de GGML:** crear kernels y operaciones fusionadas Ronin, escalares/SIMD, respetando los contratos GGML existentes. Mantener las implementaciones upstream como fallback. Validar paridad numérica, dispatch ISA y A/B de modelo completo.
2. **Capa de operaciones:** asumir operaciones calientes seleccionadas (MUL_MAT, cuantización/decuantización, normalización y kernels recurrentes) y su dispatch según forma. Instrumentar qué implementación se ejecuta realmente; no dar por hecho que un kernel está activo porque compile.
3. **Backend CPU Ronin:** introducir una frontera estrecha de backend para vistas/almacenamiento de tensores, workspaces, partición de tareas, scheduler de pool de hilos y registro de kernels. Mantener mientras tanto la construcción del grafo y las definiciones de modelos upstream.
4. **Servicios de grafo/runtime Ronin:** sustituir ejecución del grafo, planificación de memoria, gestión de KV/estado recurrente y scheduler, un subsistema cada vez. Cada sustitución debe superar pruebas diferenciales contra upstream, sanitizers, compatibilidad de modelos y gates de rendimiento integral.
5. **Stack independiente de modelos/runtime:** solo cuando backend y grafo sean estables sustituir carga GGUF/modelos, integración del tokenizer, sampling y ciclo de vida del servidor. El gate final es ejecutar el modelo completo sin el runtime upstream, con calidad de salida de referencia y victorias repetibles de velocidad frente a la baseline upstream fijada.

**Secuencia:** kernel → operación → backend → grafo/scheduler/memoria → loader/runtime de modelos → motor independiente. La identidad de Ronin no es un fork para siempre: upstream es el terreno de pruebas y la referencia de compatibilidad mientras nos ganamos cada sustitución.

### Hitos y criterios de aceptación

### Presupuesto de ejecución: ocho horas

Este bloque de trabajo tiene un **límite estricto de 8 horas**. Orden:
1. Resolver primero la reproducibilidad: investigar por qué el baseline standalone anterior dio 33,96 tok/s de prefill y el baseline del A/B pareado unos 21,05 tok/s en un runner identificado como la misma familia EPYC 9V74. No mezclar esas mediciones ni calcular ratios entre ellas.
2. Fijar SHA upstream, hash del modelo, flags, argumentos de benchmark, hilos y entorno del runner; añadir una calibración upstream antes de cada lote de torneo.
3. Ejecutar cada hipótesis aislada directamente contra el modelo completo desde el mismo SHA limpio. Ningún microbenchmark de tensores/proyecciones filtra, ordena ni promociona candidatos.
4. Ejecutar A/B pareado/intercalado de modelo completo para cada hipótesis, contabilizando preparación, caché, carga y arranque en frío.
5. Combinar solo candidatos que hayan ganado individualmente y repetir el gate integral para cada combinación.
6. Ejecutar corrección/sanitizers, publicar artefactos en bruto y mergear únicamente una mejora de velocidad repetible.

El presupuesto no justifica saltarse puertas ni forzar un merge. Si no aparece una mejora neta, repetible y medida dentro del bloque, llama.cpp se queda intacto y se documenta el bloqueo.

### Regla innegociable: solo cambios que aumenten velocidad

Solo se permite modificar el runtime mantenido de llama.cpp cuando el cambio aumenta la velocidad medida. El profiling, las pruebas, el baseline, la sincronización con upstream y la documentación pueden avanzar sin alterar el runtime. Las ganancias de microbenchmark no cuentan como evidencia de aceptación: el A/B pareado de modelo completo debe demostrar una mejora neta incluyendo setup, empaquetado, preparación, memoria y arranque en frío. Un resultado estadísticamente inconcluso no cuenta como victoria. Solo se combinan hipótesis que hayan ganado individualmente y cada combinación debe superar el mismo gate integral.

**M0 — Congelar el laboratorio (en curso)**
- Eliminar torneos y matrices automáticas disparados por push/PR.
- Auditoría de los 12 YAML de workflows en `main`: ninguno declara triggers `push`, `pull_request`, `pull_request_target` o `schedule`. Los benchmarks quedan bajo `workflow_dispatch`.
- Mantener workflows de benchmark solo manuales mientras se estabiliza la arquitectura.
- Conservar ejecuciones, logs, artefactos y mediciones históricas.
- Una ejecución que ya estaba activa antes de cambiar los triggers puede continuar; modificar los triggers no termina un job de Actions que ya está en marcha.
- Nada de bucles recurrentes ni benchmarks que se relancen a sí mismos.

**M1 — Construir el control upstream**
- Partir del commit upstream fijado y compilar su CLI/servidor CPU normal en Release.
- Registrar compilador, flags, CPU, ISA, núcleos lógicos/físicos, memoria y SHA exacto de upstream.
- Confirmar que esa revisión soporta el GGUF Qwen3.5-4B objetivo y su ruta tokenizer/plantilla.
- Mantener esta compilación upstream limpia e inmutable como control.
- **Salida:** compilación reproducible y prompt/decode correcto con el artefacto objetivo.

**M2 — Fijar baseline de modelo completo**
- Modelo: `ggml-org/Qwen3.5-4B-GGUF`, revisión `8d43d97`, archivo `Qwen3.5-4B-Q4_K_M.gguf`.
- SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e2e0c0953ef8254a89c14`.
- Primera baseline limpia completada: [run 48414330093](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48414330093), [informe](../benchmarks/results/2026-12-09-qwen35-4b-cpu-baseline-v2.md).
- Runner AMD EPYC 9V45, 4 hilos. `llama-bench`: prefill **56,039 tok/s**, decode **11,881 tok/s**. Holdout 50/50 completado, cero fallos; 8 llegaron al límite de 256 tokens. TTFT mediana 1,043 s, p90 1,253 s, RSS máximo 11,46 GiB.
- Mantener idénticos flags de compilación, contexto, orden de prompts, límite de salida, parámetros de sampling y bytes del modelo para ambas variantes. Ejecutar el holdout persistente de 50 prompts, no solo `llama-bench`.
- Registrar carga, prefill tok/s, decode tok/s, TTFT, latencia por prompt, p50/p95, RSS máximo, IDs generados y fallos. La calidad sigue sin puntuar hasta revisión ciega/humana.
- Segunda repetición limpia completada: [run 48417911168](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48417911168), AMD EPYC 7763, prefill 22,005 tok/s, decode 9,331 tok/s, 50/50 prompts, 9 truncados y 0 fallidos. La primera fue EPYC 9V45 con 56,039/11,881 tok/s. Las CPU difieren mucho: mantener baselines por familia y no promediarlas. Véase [informe de repeticiones](../benchmarks/results/2026-12-09-qwen35-4b-cpu-baseline-repeats.md). **Salida:** tres ejecuciones upstream limpias con artefactos y baseline separado por CPU; falta una repetición.

**M3 — Promocionar solo un delta Ronin que gane velocidad**

- **V8 scale-cache queda rechazado para integración tras la prueba de modelo completo.** La ejecución pareada [48425327853](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48425327853) terminó correctamente con el commit upstream fijado, los mismos bytes Qwen3.5-4B Q4_K_M y un holdout determinista de 50 prompts. Ratios medianos pareados: prefill **0,9984×**, decode **1,0034×**, tiempo total del holdout **1,0039×**, TTFT **0,9863×**; RSS máximo **+37,8 MiB**; salidas idénticas **50/50**. No superó el gate de velocidad y no es mergeable. No activar el dispatch/caché V8 en el runtime mantenido.
- V8 sí mostró señal en microkernel: ganó a upstream en las nueve comparaciones de tensores con pesos reales entre tres runners, con ratios aproximados de 1,04×–1,12×. Corrección del resumen anterior: las dos ejecuciones EPYC 7763 también ganaron (aprox. 1,04×–1,09×); la mejora a nivel tensor fue consistente en los tres artefactos. Pero no se trasladó a velocidad del modelo completo. Es una pista para profiling, no una victoria de producto.
- V7 full-copy sigue rechazado como candidato de producción: su sidecar es mucho mayor y el rendimiento dependía de la CPU. La ruta AVX-512 VNNI también queda descartada (aprox. 2,5× más lenta que upstream en los casos probados).
- Preservar el ABI del scheduler Q4_K upstream, `nrows=1`, `nrc=1`, kernel AVX2 y fallback genérico. Nada de reescribir loader, grafo o capa de modelo sin un cuello de botella medido en el modelo completo.
- El generador de parche y workflow del experimento V8 quedan como material histórico de investigación. El resultado integral V8 cierra esta implementación; el siguiente trabajo Q4_K debe atacar el cuello de botella real o el coste de amortización, no reactivar el mismo camino.
- **Salida:** cualquier candidato nuevo debe superar corrección y demostrar una mejora neta repetible del modelo completo, incluyendo setup, preparación, memoria y arranque en frío. Si no, no se integra.
**M4 — Torneo controlado de hipótesis y combinaciones ganadoras**
- Crear parches aislados, cada uno derivado independientemente del mismo SHA upstream; upstream limpio siempre será el control. Ninguna variante hereda los cambios de otra.
- Torneo manual acotado de hipótesis con justificación de profiling: GEMV Q4_K preparado, reutilización de activaciones, preparación/mmap directo, caché/dispatch y planificación CPU. Todas las hipótesis se prueban directamente en el modelo completo. Los microbenchmarks de tensores/proyecciones quedan excluidos del proceso de decisión: ya mostraron mejoras locales que desaparecieron en inferencia integral. Solo pueden usarse después, como diagnóstico de por qué ganó o perdió una variante.
- Una hipótesis solo gana si mejora de forma repetible el A/B del modelo completo. Los perdedores se descartan; no se arrastran a combinaciones.
- Combinar únicamente ganadores individuales: primero por parejas y después conjuntos mayores solo si las parejas muestran sinergia. Cada combinación debe superar de nuevo el gate integral.
- A/B pareado/intercalado en el mismo runner, alternando orden y con al menos cinco repeticiones tras calentamiento. Un experimento controlado activo cada vez; sin bucles automáticos ni fan-out descontrolado.
- Repetir en al menos tres runners antes de afirmar una victoria CPU general; si no, limitar la afirmación a la CPU/ISA medida.
- Comparar prefill y decode por separado, incluyendo carga/arranque en frío, TTFT, p50/p95, RSS máximo, corrección y preparación.
- **Salida:** integrar solo el conjunto mínimo de parches que aumente de forma repetible la velocidad neta del modelo completo sin regresiones materiales. Si una variante o combinación no gana, se elimina.

**M5 — Simplificar el producto**
- Conservar la interfaz y superficie funcional upstream; sacar del camino de producción los subsistemas Ronin duplicados.
- Minimizar parches, ramas, asignaciones, copias, capas de dispatch y complejidad de compilación.
- Mantener compatibilidad con upstream y hacer rutinaria la sincronización.
- **Salida:** conjunto pequeño y revisable de parches Ronin, cada uno con una justificación concreta.

**M6 — Ampliar solo después de demostrar Qwen3.5**
- Probar otros GGUF actuales cuando el objetivo Qwen3.5 pase el gate integral.
- Añadir familias CPU/ISA según entornos reales medidos, no por matrices especulativas.
- RAG/embeddings será una línea posterior independiente; no debe distraer de la primera victoria end-to-end.

### Contrato de benchmark

Un resultado solo se promociona si incluye:
1. SHA exacto de upstream y commit del parche Ronin;
2. revisión, nombre y SHA-256 del modelo;
3. CPU, ISA, compilador, flags, hilos y memoria;
4. mismo corpus/orden de prompts, contexto, sampling y límite de generación;
5. evidencia de corrección de tensores/logits o tokens generados;
6. coste de preparación en frío, rendimiento en caliente y memoria adicional;
7. prefill/decode integral, TTFT, p50/p95 y RSS máximo;
8. artefactos en bruto y ejecuciones repetidas.

El ratio de un microkernel es solo una herramienta de diagnóstico. No es un resultado de producto. Un kernel más rápido que ralentiza el modelo completo se rechaza.

### Calibración de baseline (2026-12-10)

Ya existe el workflow manual `.github/workflows/benchmark-upstream-fullmodel-baseline-calibration.yml`. Compila upstream limpio y ejecuta cinco holdouts independientes de 50 prompts sobre el modelo completo. Cada repetición carga el modelo, hace tres prompts de calentamiento en el mismo proceso y después mide los 50 prompts. Omite `llama-bench` y cualquier microbenchmark de tensores/proyecciones. Sirve para cuantificar la variabilidad del runner y fijar una baseline limpia antes del siguiente candidato. GitHub Actions lo reconoce como workflow activo, pero **todavía no se ha lanzado**: no hay nuevas mediciones de calibración.

### Nueva cartera de optimizaciones H11–H20 (2026-12-10)

Se documentaron diez hipótesis independientes orientadas a eliminar trabajo repetido en el camino real de Qwen3.5: GEMV Q4_K multi-row; reutilización de cuantización Q8_K; fusión RMSNorm→cuantización; reutilización de metadatos Q4_K; fusión de operaciones Gated DeltaNet; eliminación de conversiones redundantes; granularidad del scheduler; zero-fill evitable; reutilización segura de workspace; y afinidad/first-touch de workers.

El análisis parte de una cautela nueva: la repetición T05 dio +3,75 %, +3,95 % y −8,07 % de decode en tres parejas, con media geométrica −0,28 %, aunque las respuestas fueron idénticas. Por tanto, la mejora no se considera repetible. El runner de esa ejecución expuso 4 CPU lógicas y 2 cores físicos AMD EPYC 7763; la variación de planificación/topología debe medirse.

**Documento de trabajo:** [10 nuevas hipótesis de modelo completo](10_NEW_FULLMODEL_HYPOTHESES_2026-12-10.md).

Estas son hipótesis, no resultados. H12/H14/H16/H18/H19 requieren demostrar primero que existe trabajo redundante. H11/H13/H15 requieren pruebas numéricas y de memoria antes del holdout. Cada candidato se probará aislado contra upstream limpio; mínimo cinco parejas intercaladas, 50 prompts, misma máquina y configuración. No se harán diez compilaciones concurrentes sobre runners distintos para fingir un torneo pareado. Ninguna mejora de microkernel autoriza un merge.

### Licencias y limpieza upstream

La revisión upstream elegida tiene licencia MIT. Al copiar archivos de upstream se conservan los avisos de copyright y la licencia MIT de los autores de ggml. Se mantienen los avisos del código escrito por Ronin, se registran por separado dependencias de terceros y no se asume que los pesos del modelo heredan la licencia del código. Cada archivo importado o modificado debe poder rastrearse a su revisión fuente.


## Evidence update — 2026-12-16

The acceptance policy is now explicitly **smallest repeatable positive full-model win**, not a fixed percentage target. A sub-1% gain is eligible when it survives independent interleaved pairs against the same pristine control, with identical model bytes, prompt set, build flags, CPU/thread settings and workload. Exact generated-token parity is preferred; if a candidate intentionally changes outputs, it requires a separate quality evaluation and cannot be called a parity-preserving speedup. Report every metric and pair, including regressions and RSS.

Current measured status:
- H28 direct MUL_MAT output path: ten interleaved full-model pairs across two runs, exact response parity. Aggregate decode geometric mean approximately +0.25%, prefill +0.13%, wall approximately 0.13% slower. Keep as a correctness-preserving cleanup/research candidate; do not call it a net speed win.
- H28 + T05 combined: first three-pair full-model run was effectively neutral (decode +0.20%, prefill −0.81%, TTFT −0.73%, wall +0.12%), exact parity 3/3 pairs and 50/50 successful prompts per arm. The second clean run must complete and its raw artifact be inspected before any conclusion.
- Prepared full-row Q4_K GEMV: 1.080×, 1.046× and 1.048× versus pinned upstream x86 on three runners, 21 interleaved repetitions, real Qwen3.5 tensor weights and reference parity. This is a one-layer kernel result using synthetic Q8_K activations, not a full-model win. Its benchmark-only prepared representation is not yet integrated into the production projection path.
- Q4_K tiled-path experiment: timing gains are not accepted as quality-preserving because exact response equality was 27/50 prompts.

Next engineering priority: integrate the compact prepared-scale metadata into the actual model-lifetime projection path without copying the full weight payload; measure initialization cost, sidecar memory, unload lifecycle, non-AVX2 fallback, and complete-model output/performance. The model's existing read-only mmap and tensor registry are the ownership boundary; avoid process-global mutable caches.
