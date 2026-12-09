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

**M0 — Freeze the laboratory (in progress)**
- Stop automatic push/PR benchmark tournaments and matrix fan-out.
- Keep benchmark workflows manual via `workflow_dispatch` while the architecture settles.
- Preserve existing runs, logs, artifacts and historical measurements.
- One active run already started before the trigger changes may continue; trigger changes do not terminate a running GitHub Actions job.
- The completed native Qwen3.5 10-way tournament produced no win: best VNNI/4-thread result 3.06 tok/s versus llama.cpp 10.14 tok/s (0.302×). The custom native runtime is rejected as the production path; see [the measured report](QWEN35_NATIVE_DECODE_TOURNAMENT_2026-12-09.md).
- No recurring or self-triggering benchmark loops.

**M1 — Establish the upstream control build**
- Run the manual-only `.github/workflows/bootstrap-upstream-base.yml` to publish a SHA-256 source snapshot on `ronin-upstream-base`. Ronin's repository uses SHA-256 object IDs while upstream uses SHA-1; a direct history conversion failed on an upstream submodule gitlink, so the snapshot preserves the pinned working-tree contents and flattens pinned submodule contents rather than claiming to preserve upstream history.
- Record the original upstream SHA-1 pin `756aea708a097e27c1aa437c4f1a2059c592ab8a` in `RONIN_UPSTREAM_PIN.md` and the new SHA-256 snapshot head separately. The workflow refuses to overwrite a branch with a different source pin.
- Build the normal CPU CLI/server using a fixed Release profile.
- Record compiler, flags, CPU model, available ISA, logical/physical cores, memory and exact upstream SHA.
- Confirm that the pinned source supports the target Qwen3.5-4B GGUF and its tokenizer/template path.
- Keep this build pristine and immutable for the paired experiment.
- **Exit:** reproducible build and a successful baseline prompt/decode on the target artifact.

**M2 — Lock the full-model baseline**
- Model: `ggml-org/Qwen3.5-4B-GGUF`, revision `8d43d97`, file `Qwen3.5-4B-Q4_K_M.gguf`.
- Model SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.
- Start with 4 CPU threads; same host, build flags, context, prompt order, output cap, sampling settings and model bytes for both variants.
- Run the persistent 50-prompt holdout, not just `llama-bench`.
- Record load time, prefill tok/s, decode tok/s, TTFT, per-prompt latency, p50/p95, peak RSS, generated token IDs and failures.
- **Exit:** three repeatable pristine-upstream runs with raw JSON/CSV artifacts and a stable baseline. Existing llama.cpp baseline results are historical reference, not a substitute for this new matched baseline.

**M3 — Integrate one Ronin delta**
- The prepared full-row V7 AVX2 kernel is the only promising candidate: two independent three-runner interleaved synthetic tournaments measured 1.062×–1.102× (median 1.078×) and 1.051×–1.083× (median 1.054×), with matching checksums. A real Qwen3.5 Q4_K tensor test measured about 1.046×–1.080× with synthetic Q8_K activations. None of these is a full-model result. See [the measured tournament report](UPSTREAM_Q4K_HYPOTHESIS_TOURNAMENT_2026-12-09.md).
- The first V7 prototype uses a full prepared-block copy. Its +2.78% figure compares prepared-block size with canonical Q4_K block size; it does not represent total RSS when the original GGUF tensor and a separate prepared buffer coexist.
- Next candidate: a metadata-only sidecar containing 16 unpacked scale/min bytes per Q4_K block (11.1% of canonical Q4_K payload size), while reading `d`, `dmin` and `qs` directly from the original mmap-backed tensor. This layout is a new hypothesis and has not been measured. See [the sidecar design and acceptance gate](UPSTREAM_Q4K_PREPARED_META_SIDECAR_2026-12-09.md).
- The Ronin AVX-512 VNNI row kernel is rejected: it measured about 2.5×–3.3× slower than upstream x86 across three CPU runners. Do not dispatch it as an optimization.
- Keep upstream's scheduler ABI, `nrows=1`, `nrc=1`, AVX2 implementation and generic fallback unchanged. Attach the metadata sidecar only to eligible CPU-only Q4_K tensors with a model-owned lifetime; upstream remains the default/fallback.
- Use `.github/workflows/benchmark-upstream-prepared-q4k.yml` for the paired persistent-server full-model A/B. The VNNI workflow remains a negative diagnostic; its previous full-model attempt stopped at a stale `llama-cli` target before A/B and produced no throughput result.
- Read the exact upstream GGML CPU operation selected for this tensor/shape/ISA before changing anything; do not replace the loader, graph or model layer.
- Keep upstream's kernel as the control and fallback. Keep scalar/oracle tests for numerical correctness.
- Charge weight preparation, cache allocation, extra bytes and cold-start overhead to any prepared-weight candidate.
- **Exit:** identical output contract and tensor/logit agreement within an explicit tolerance; no unsupported-ISA execution; no extra copy unless amortized and measured.

**M4 — Paired complete-model A/B**
- Build pristine and Ronin-patched variants from the same upstream SHA and toolchain.
- Run sequential/interleaved A/B on one CPU runner; alternate order to reduce cache/order bias.
- One hypothesis and one candidate per experiment; no 10-way tournament.
- Minimum five measured repetitions after warmup per variant, with median, p90 and variance.
- Repeat on at least three independent runners before claiming a general CPU win; otherwise state the exact CPU family/ISA scope.
- Compare prefill and decode separately. Include load time, TTFT, p50/p95 and peak RSS.
- **Exit:** a repeatable full-model improvement with declared correctness and quality checks. If speed does not improve, remove or revise the patch rather than inventing a win.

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

**M0 — Congelar el laboratorio (en curso)**
- Eliminar torneos y matrices automáticas disparados por push/PR.
- Mantener workflows de benchmark solo bajo `workflow_dispatch` mientras se estabiliza la arquitectura.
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
- Empezar con 4 hilos CPU; mismo host, flags, contexto, orden de prompts, límite de salida, parámetros de sampling y bytes del modelo para ambas variantes.
- Ejecutar el holdout persistente de 50 prompts, no solo `llama-bench`.
- Registrar carga, prefill tok/s, decode tok/s, TTFT, latencia por prompt, p50/p95, RSS máximo, IDs generados y fallos.
- **Salida:** tres ejecuciones upstream limpias y repetibles con artefactos JSON/CSV en bruto. Los baselines antiguos de llama.cpp son referencia histórica, no sustituyen esta nueva medición pareada.

**M3 — Integrar un único delta Ronin**
- El kernel AVX2 V7 full-row preparado es el único candidato prometedor: dos torneos sintéticos intercalados e independientes en tres runners midieron 1,062×–1,102× (mediana 1,078×) y 1,051×–1,083× (mediana 1,054×), con checksums coincidentes. Un tensor Q4_K real de Qwen3.5 midió aproximadamente 1,046×–1,080× con activaciones Q8_K sintéticas. Ninguna prueba es de modelo completo. Véase [el informe medido](UPSTREAM_Q4K_HYPOTHESIS_TOURNAMENT_2026-12-09.md).
- El primer prototipo V7 usa una copia de bloques preparados. El +2,78% compara el tamaño de un bloque preparado con el bloque Q4_K canónico; no representa el RSS total si conviven el tensor GGUF original y un buffer preparado separado.
- Siguiente candidato: sidecar solo de metadatos con 16 bytes de escalas/mínimos por bloque Q4_K (11,1% del payload Q4_K canónico), leyendo `d`, `dmin` y `qs` directamente del tensor original mmap. Esta disposición es una hipótesis nueva y aún no está medida. Véase [el diseño del sidecar y su criterio de aceptación](UPSTREAM_Q4K_PREPARED_META_SIDECAR_2026-12-09.md).
- El kernel Ronin AVX-512 VNNI queda rechazado: midió aproximadamente 2,5×–3,3× más lento que upstream x86 en tres runners. No activarlo mediante dispatch.
- Mantener intactos el ABI del scheduler upstream, `nrows=1`, `nrc=1`, el kernel AVX2 upstream y el fallback genérico. Adjuntar el sidecar solo a tensores Q4_K elegibles en CPU, con ciclo de vida propiedad del modelo; upstream sigue como default/fallback.
- Usar `.github/workflows/benchmark-upstream-prepared-q4k.yml` para el A/B pareado con servidor persistente. El workflow VNNI queda como diagnóstico negativo: su intento de modelo completo se detuvo por un objetivo `llama-cli` obsoleto antes del A/B y no produjo throughput.
- **Salida:** mismo contrato de salida y acuerdo tensor/logits dentro de tolerancia explícita; ninguna instrucción ISA no soportada; ninguna copia extra salvo que esté amortizada y medida.

**M4 — A/B pareado de modelo completo**
- Compilar upstream limpio y variante Ronin desde el mismo SHA upstream y toolchain.
- Ejecutar A/B secuencial/intercalado en un runner; alternar el orden para reducir sesgos de caché/orden.
- Una hipótesis y un candidato por experimento; no volver a torneos de diez variantes.
- Mínimo cinco repeticiones medidas tras calentamiento por variante, con mediana, p90 y varianza.
- Repetir en al menos tres runners independientes antes de afirmar una victoria general CPU; de lo contrario, declarar la familia/ISA exacta donde aplica.
- Comparar prefill y decode por separado. Incluir carga, TTFT, p50/p95 y RSS máximo.
- **Salida:** mejora integral repetible con corrección y calidad declaradas. Si no mejora el modelo completo, se retira o revisa el parche; no se inventa una victoria.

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
