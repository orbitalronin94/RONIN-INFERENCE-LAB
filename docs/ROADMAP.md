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

### Milestones and acceptance gates

### Eight-hour execution envelope

The current work block has an **8-hour hard budget**. Order of work:
1. Freeze and finish the pinned pristine Qwen3.5 baseline.
2. Run the three-runner real-GGUF Q4_K/V7 projection A/B.
3. If (and only if) the real-weight gate wins, prove prepared-cache lifetime, invalidation, memory bounds and fallback safety.
4. Run paired full-model upstream-versus-candidate A/B with preparation and cold-start charged.
5. Combine only candidates that have already won individually; re-run the full-model gate.
6. Run correctness/sanitizer checks, publish raw results and either merge a speed winner or remove the losing candidate.

The budget is not a reason to skip a gate or force a merge. If a candidate does not produce a repeatable net speed increase within the block, leave llama.cpp unchanged and report the blocker.

### Non-negotiable speed-only rule

A code change to the maintained llama.cpp runtime is allowed only when it increases measured speed. Profiling, tests, baseline work, upstream synchronization and documentation may proceed without runtime changes. A candidate that only wins a microbenchmark is not mergeable; full-model paired A/B must show a net speed gain after charging setup, packing, preparation, memory and cold-start. A statistically inconclusive result is not a win. Only individually winning candidates may be combined, and every combination must pass the same full-model gate.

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
- Model SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.
- First clean baseline completed: [run 48414330093](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48414330093), [report](../benchmarks/results/2026-12-09-qwen35-4b-cpu-baseline-v2.md).
- Runner AMD EPYC 9V45, 4 threads. `llama-bench`: prefill **56.039 tok/s**, decode **11.881 tok/s**. 50/50 prompts completed, zero failed; 8 reached the 256-token cap. Median TTFT 1.043 s, p90 1.253 s, peak child RSS 11.46 GiB.
- Keep identical build flags, context, prompt order, output cap, sampling settings and model bytes for both variants. Run the persistent 50-prompt holdout, not just `llama-bench`.
- Record load time, prefill tok/s, decode tok/s, TTFT, per-prompt latency, p50/p95, peak RSS, generated token IDs and failures. Quality remains unscored until blind/human review.
- Second clean repeat completed: [run 48417911168](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48417911168), AMD EPYC 7763, prefill 22.005 tok/s, decode 9.331 tok/s, 50/50 prompts, 9 truncated, 0 failed. Run 1 was EPYC 9V45 at 56.039/11.881 tok/s. The CPUs differ materially; keep per-CPU baselines and never average them. See [repeat report](../benchmarks/results/2026-12-09-qwen35-4b-cpu-baseline-repeats.md). **Exit:** three independent pristine runs with raw artifacts and CPU-stratified baseline; one more repeat remains.

**M3 — Promote only a speed-winning Ronin delta**
- Current preferred candidate: V8 AVX2 full-row with a scale-only sidecar. It passed parity and beat upstream on all nine real-weight comparisons across three runners (median 1.074×, range 1.042×–1.121×), with ~2e-6 max absolute error. It uses 1,474,560 bytes per 13,271,040-byte tensor and costs 0.81–1.11 ms to prepare. Q8_K activations were synthetic, not captured model activations. V7 full-copy is not portable: it loses on EPYC 7763 and uses 9.25× more sidecar memory. Next: integrate V8 behind the upstream Q4_K operation, keep upstream default/fallback, and run paired full-model A/B. Three independent three-runner interleaved kernel tournaments beat pinned upstream GGML x86 on all nine runner executions. Run 1: 1.062×–1.078× (median 1.074×); run 2: 1.051×–1.083× (median 1.054×); run 3: 1.069×–1.095× (median 1.073×). Checksums matched; the independent 10,000-random-block reference test also passed on all three runners. These are synthetic warm-projection results, not full-model wins. Preparation cost was about 3.1–5.4 ms. Memory accounting correction: the full prepared sidecar is 9,699,328 bytes in addition to the 9,437,184-byte mapped tensor; the earlier +262,144-byte figure was only a size delta, not incremental memory. V8 scale-only sidecar (16 bytes/block) passed the independent 10,000-block reference test on three runners [run 48421841811](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48421841811) and the real-weight A/B on all nine tensor/runner comparisons [run 48422329821](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48422329821). See [the measured tournament report](UPSTREAM_Q4K_HYPOTHESIS_TOURNAMENT_2026-12-09.md).
- **Real-weight gate passed on one runner:** corrected run [48420237579](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420237579) initialized GGML CPU FP16 tables and compared three real Qwen3.5 Q4_K tensors. V7 measured 1.032×–1.115× (median 1.069×) with max absolute error ~2e-6; preparation 2.6–3.8 ms. The full prepared sidecar is 13,639,680 bytes per tensor in addition to the 13,271,040-byte mapped source; the earlier +368,640-byte figure was only a size delta. V7 then beat upstream on all nine real-tensor comparisons across three runners [run 48420739479](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420739479), median 1.067×, range 1.026×–1.289×, max absolute error ~2e-6. Activations were deterministic synthetic Q8_K. V8 scale-only now passes the independent 10,000-block test on three runners; its real-tensor speed and preparation-cost A/B is pending. Only after V8/V7 representation choice will we build the bounded cache and run full-model A/B.
- V7 is **not integrated into the maintained runtime yet**. Next gate: `.github/workflows/benchmark-q4k-real-tensor.yml` compares it against upstream on the largest real Qwen3.5 Q4_K projection tensors, using identical deterministic synthetic Q8_K activations. This isolates real weight distributions and amortization before any runtime patch. If that loses or is inconclusive, stop. If it wins, prove a safe tensor-lifetime/cache design and then measure complete Qwen3.5 with preparation, cache, memory and cold-start costs included. If full-model speed does not improve, discard V7 and continue profiling.
- The current Ronin AVX-512 VNNI implementation is rejected: about 2.5× slower than upstream x86 on both VNNI-capable runners. Do not dispatch it.
- Preserve upstream's scheduler ABI, `nrows=1`, `nrc=1`, AVX2 kernel and generic fallback unless a tested candidate wins. No loader, graph or model-layer rewrite.
- Use `.github/workflows/benchmark-q4k-ggml-upstream.yml` for bounded manual kernel experiments. Full-model tests must compare clean upstream and one candidate from the exact same SHA, model bytes and toolchain.
- **Exit:** correctness passes and paired full-model prefill/decode speed increases net of setup, preparation and memory cost, with no material latency or workload regression. Otherwise do not merge.

**M4 — Controlled hypothesis tournament and winner combinations**
- Create isolated candidate patches, each derived independently from the same pinned upstream SHA; pristine upstream remains the control. No candidate inherits another candidate's changes.
- Run the bounded manual tournament on the hypotheses that have a concrete profiling rationale: prepared Q4_K full-row, activation reuse, direct mmap/preparation, cache/dispatch and CPU scheduling. Microbenchmarks are a triage filter, not a promotion gate.
- Only hypotheses with repeatable positive A/B evidence proceed to full-model testing. Reject losers immediately; do not carry them into combinations.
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
5. tensor/logit or generated-token correctness evidence;
6. cold preparation cost, warm performance and memory overhead;
7. full-model prefill/decode, TTFT, p50/p95 and peak RSS;
8. raw artifacts and repeated runs.

A microkernel speed ratio is a diagnostic only. It is not a product result. A faster kernel that makes the complete model slower is rejected.

### License and upstream hygiene

The selected upstream revision is MIT-licensed. Preserve the ggml authors' copyright and MIT notice for copied upstream files. Keep Ronin-authored code's notices, track any third-party components separately, and do not assume that model weights inherit the code license. Every imported or modified upstream file must remain traceable to its source revision.

---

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

### Hitos y criterios de aceptación

### Presupuesto de ejecución: ocho horas

Este bloque de trabajo tiene un **límite estricto de 8 horas**. Orden:
1. Cerrar y fijar el baseline limpio de Qwen3.5.
2. Ejecutar el A/B de V7 con tensores Q4_K reales del GGUF en tres runners.
3. Solo si gana con pesos reales, demostrar ciclo de vida/invalidez de caché, límites de memoria y fallback seguro.
4. Ejecutar A/B pareado del modelo completo contra upstream, incluyendo preparación y arranque en frío.
5. Combinar únicamente candidatos que ya hayan ganado por separado y repetir el gate integral.
6. Ejecutar pruebas de corrección/sanitizers, publicar resultados en bruto y mergear una mejora o retirar el candidato perdedor.

El presupuesto no justifica saltarse puertas ni forzar un merge. Si no aparece una mejora neta, repetible y medida dentro del bloque, llama.cpp se queda intacto y se documenta el bloqueo.

### Regla innegociable: solo cambios que aumenten velocidad

Solo se permite modificar el runtime mantenido de llama.cpp cuando el cambio aumenta la velocidad medida. El profiling, las pruebas, el baseline, la sincronización con upstream y la documentación pueden avanzar sin alterar el runtime. Ganar un microbenchmark no permite mergear: el A/B pareado de modelo completo debe demostrar una mejora neta incluyendo setup, empaquetado, preparación, memoria y arranque en frío. Un resultado estadísticamente inconcluso no cuenta como victoria. Solo se combinan hipótesis que hayan ganado individualmente y cada combinación debe superar el mismo gate integral.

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
- SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.
- Primera baseline limpia completada: [run 48414330093](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48414330093), [informe](../benchmarks/results/2026-12-09-qwen35-4b-cpu-baseline-v2.md).
- Runner AMD EPYC 9V45, 4 hilos. `llama-bench`: prefill **56,039 tok/s**, decode **11,881 tok/s**. Holdout 50/50 completado, cero fallos; 8 llegaron al límite de 256 tokens. TTFT mediana 1,043 s, p90 1,253 s, RSS máximo 11,46 GiB.
- Mantener idénticos flags de compilación, contexto, orden de prompts, límite de salida, parámetros de sampling y bytes del modelo para ambas variantes. Ejecutar el holdout persistente de 50 prompts, no solo `llama-bench`.
- Registrar carga, prefill tok/s, decode tok/s, TTFT, latencia por prompt, p50/p95, RSS máximo, IDs generados y fallos. La calidad sigue sin puntuar hasta revisión ciega/humana.
- Segunda repetición limpia completada: [run 48417911168](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48417911168), AMD EPYC 7763, prefill 22,005 tok/s, decode 9,331 tok/s, 50/50 prompts, 9 truncados y 0 fallidos. La primera fue EPYC 9V45 con 56,039/11,881 tok/s. Las CPU difieren mucho: mantener baselines por familia y no promediarlas. Véase [informe de repeticiones](../benchmarks/results/2026-12-09-qwen35-4b-cpu-baseline-repeats.md). **Salida:** tres ejecuciones upstream limpias con artefactos y baseline separado por CPU; falta una repetición.

**M3 — Promocionar solo un delta Ronin que gane velocidad**
- Único candidato en investigación: V7 AVX2 full-row con escalas preparadas. Todavía no ha superado la puerta de corrección con GGUF real. Tres torneos intercalados independientes en tres runners ganaron a GGML x86 upstream en las nueve ejecuciones. Torneo 1: 1,062×–1,078× (mediana 1,074×); torneo 2: 1,051×–1,083× (mediana 1,054×); torneo 3: 1,069×–1,095× (mediana 1,073×). Checksums coincidentes; la prueba independiente de 10.000 bloques aleatorios también pasó en los tres runners. Son resultados de proyección sintética en caliente, no victorias de modelo completo. Preparar cuesta aproximadamente 3,1–5,4 ms y añade 262.144 bytes para el tensor probado. Véase [el informe medido](UPSTREAM_Q4K_HYPOTHESIS_TOURNAMENT_2026-12-09.md).
- **Puerta de pesos reales superada en un runner:** el run corregido [48420237579](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420237579) inicializó las tablas FP16 de GGML y comparó tres tensores Q4_K reales de Qwen3.5. V7 midió 1,032×–1,115× (mediana 1,069×), con error absoluto máximo ~2e-6; preparar cuesta 2,6–3,2 ms y añade 368.640 bytes por tensor. Las activaciones Q8_K eran sintéticas y solo se probó un Intel Xeon. Siguiente puerta: repetir en tres runners antes de integrar caché o probar el modelo completo.
- V7 **todavía no está integrado en el runtime mantenido**. Primero hay que demostrar un ciclo de vida/caché seguro por tensor y medir Qwen3.5 completo incluyendo preparación, caché, memoria y arranque en frío. Si no aumenta la velocidad integral, se descarta y seguimos perfilando.
- La implementación Ronin AVX-512 VNNI queda rechazada: aproximadamente 2,5× más lenta que upstream x86 en los dos runners compatibles. No activarla.
- Preservar el ABI del scheduler upstream, `nrows=1`, `nrc=1`, el kernel AVX2 y el fallback genérico salvo que un candidato probado gane. Nada de reescribir loader, grafo o capa de modelo.
- Usar `.github/workflows/benchmark-q4k-ggml-upstream.yml` para experimentos manuales sintéticos acotados y `.github/workflows/benchmark-q4k-real-tensor.yml` para la siguiente puerta con pesos Q4_K reales del GGUF y activaciones Q8_K deterministas. Las pruebas integrales deben comparar upstream limpio y un candidato desde el mismo SHA, modelo y toolchain.
- **Salida:** corrección aprobada y aumento neto de velocidad en prefill/decode del modelo completo, incluyendo preparación y memoria, sin regresiones materiales. Si no gana, no se integra.

**M4 — Torneo controlado de hipótesis y combinaciones ganadoras**
- Crear parches aislados, cada uno derivado independientemente del mismo SHA upstream; upstream limpio siempre será el control. Ninguna variante hereda los cambios de otra.
- Torneo manual acotado de hipótesis con justificación de profiling: GEMV Q4_K preparado, reutilización de activaciones, preparación/mmap directo, caché/dispatch y planificación CPU. Los microbenchmarks solo filtran candidatos.
- Solo las hipótesis con A/B positivo y repetible pasan al modelo completo. Los perdedores se descartan; no se arrastran a combinaciones.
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

### Licencias y limpieza upstream

La revisión upstream elegida tiene licencia MIT. Al copiar archivos de upstream se conservan los avisos de copyright y la licencia MIT de los autores de ggml. Se mantienen los avisos del código escrito por Ronin, se registran por separado dependencias de terceros y no se asume que los pesos del modelo heredan la licencia del código. Cada archivo importado o modificado debe poder rastrearse a su revisión fuente.
