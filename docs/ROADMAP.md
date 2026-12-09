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
| GGUF reader | Metadata, tensors, mmap, validation | Not implemented |
| Execution graph | Build and schedule operators | Not implemented |
| KV cache | Allocation, layout, quantization, reuse | Not implemented |
| Runtime API | Load, tokenize, prefill, decode, cancel | Not implemented |
| Benchmark harness | Correctness, latency, throughput, memory | Partial |

### Milestones and acceptance gates

**R0 — Kernel correctness (active)**
- Randomized scales, minima, quant values and edge cases.
- Direct parity with canonical GGML Q4_K × Q8_K.
- Sanitizers, undefined-behavior checks and CPU fallback tests.
- Cache-resident, cache-thrashing and streaming measurements.
- Exit: independent parity across randomized cases and stable benchmark harness.

**R1 — Multi-block/multi-row GEMV**
- One, four and sixteen output rows where appropriate.
- Transformer-like projection dimensions.
- Report ns/output, effective bandwidth, checksums and variance.
- Compare with pinned llama.cpp on the same host.
- Exit: numerical parity and documented cache/streaming performance.

**R2 — GGUF reader and tensor layer**
- Defensive metadata/tensor parsing; validate offsets, shapes, alignment, types and bounds.
- Reject unsupported tensor types explicitly.
- Avoid full weight dequantization when fused execution is possible.
- Exit: malformed-file tests and exact tensor extraction on fixtures.

**R3 — Minimal transformer execution**
- Choose one architecture and implement embeddings, RMSNorm, RoPE, attention, KV cache, MLP/SwiGLU and output projection.
- Compare intermediate tensors and final logits against a pinned reference.
- Exit: documented logits parity on a small model.

**R4 — Runtime and scheduler**
- Stable local CLI/API, model lifecycle, bounded memory, thread policy, cancellation and diagnostics.
- Explicit tokenizer and chat-template support.
- Batch=1 latency first; batching is a separate throughput track.
- Exit: repeatable execution and robust failure handling.

**R5 — End-to-end performance**
- Same model artifact/hash and host against pinned llama.cpp.
- Report load time, prefill/decode tokens/s, TTFT, total latency and peak RSS.
- At least three measured repetitions after warmup.
- Exit: reproducible improvement on a defined workload with acceptable output parity and stability. Publish wins and losses.

**R6 — Advanced CPU research**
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
- A three-runner Q4_K multi-row matrix (Actions run 48304407580) covered 16 KiB, 256 KiB, 8 MiB, 64 MiB and 512 MiB working sets, with 4/16/64 output rows: 45 measured cases across AMD EPYC 9V45 (32 MiB L3), AMD EPYC 9V74 (32 MiB L3) and Intel Xeon 6975P-C (480 MiB L3). Scalar, AVX2 and shared-activation parity/checksums matched in every case.
- On the 512 MiB set (actual 540–545 MB), shared activation was 1.023–1.215× faster across all nine host/row combinations (about 2.3–17.7% lower median ns/output block). At 64 MiB the range was 0.897–1.117×; small L1 cases were noisy and one 64-row case regressed substantially. The result is cache/CPU/shape-dependent, not a universal win.
- These remain kernel-level measurements, not end-to-end model speed or a comparison against llama.cpp's optimized kernel. The 512 MiB set exceeds the observed LLCs, including the 480 MiB Xeon LLC, but only narrowly on that host.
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
| Lector GGUF | Metadatos, tensores, mmap, validación | No implementado |
| Grafo de ejecución | Construcción y planificación | No implementado |
| KV cache | Reserva, layout, cuantización, reutilización | No implementado |
| API runtime | Cargar, tokenizar, prefill, decode, cancelar | No implementado |
| Harness benchmark | Corrección, latencia, throughput, memoria | Parcial |

### Hitos y criterios de aceptación

**R0 — Corrección de kernels (activo)**
- Escalas, mínimos, valores cuantizados y casos límite aleatorios.
- Paridad directa con GGML canónico Q4_K × Q8_K.
- Sanitizers, comportamiento indefinido y pruebas de fallback CPU.
- Mediciones en caché, con expulsión de caché y de streaming.
- Salida: paridad independiente en casos aleatorios y harness estable.

**R1 — GEMV multibloque/multifila**
- Una, cuatro y dieciséis filas de salida cuando corresponda.
- Dimensiones similares a proyecciones Transformer.
- Informar ns/salida, ancho de banda efectivo, checksums y varianza.
- Comparar con llama.cpp fijado en el mismo host.
- Salida: paridad numérica y perfil documentado de caché/streaming.

**R2 — Lector GGUF y capa tensorial**
- Analizar metadatos/tensores defensivamente; validar offsets, formas, alineación, tipos y límites.
- Rechazar explícitamente tipos no soportados.
- Evitar dequantizar todos los pesos cuando sea posible fusionar operaciones.
- Salida: pruebas de archivos malformados y extracción exacta de tensores.

**R3 — Ejecución Transformer mínima**
- Elegir una arquitectura e implementar embeddings, RMSNorm, RoPE, atención, KV cache, MLP/SwiGLU y proyección de salida.
- Comparar tensores intermedios y logits finales con una referencia fijada.
- Salida: paridad de logits documentada en un modelo pequeño.

**R4 — Runtime y planificador**
- CLI/API local estable, ciclo de vida del modelo, memoria acotada, política de hilos, cancelación y diagnóstico.
- Soporte explícito de tokenizer y chat templates.
- Primero latencia batch=1; batching como línea independiente.
- Salida: ejecución repetible y gestión robusta de fallos.

**R5 — Rendimiento integral**
- Mismo artefacto/hash del modelo y mismo host frente a llama.cpp fijado.
- Informar carga, tokens/s de prefill/decode, TTFT, latencia total y RSS máximo.
- Al menos tres repeticiones medidas tras el calentamiento.
- Salida: mejora reproducible en una carga definida con paridad y estabilidad aceptables. Publicar victorias y derrotas.

**R6 — Investigación avanzada CPU**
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
- La matriz GEMV Q4_K de tres runners (Actions run 48304407580) cubrió working sets de 16 KiB, 256 KiB, 8 MiB, 64 MiB y 512 MiB, con 4/16/64 filas: 45 casos en AMD EPYC 9V45 (L3 32 MiB), AMD EPYC 9V74 (L3 32 MiB) e Intel Xeon 6975P-C (L3 480 MiB). La paridad y los checksums escalar/AVX2/activaciones compartidas coincidieron en todos los casos.
- En el conjunto de 512 MiB (540–545 MB reales), compartir activaciones fue 1,023–1,215× más rápido en las nueve combinaciones de host/filas (aprox. 2,3–17,7% menos ns/bloque de salida). En 64 MiB el rango fue 0,897–1,117×; los casos L1 pequeños tienen ruido y un caso de 64 filas regresó de forma notable. Depende de CPU, caché y forma: no es una victoria universal.
- Siguen siendo mediciones de kernel, no velocidad integral de modelos ni comparación contra el kernel optimizado de llama.cpp. Los 512 MiB superan las LLC observadas, incluida la LLC de 480 MiB del Xeon, aunque por poco en ese host.
- Segunda matriz independiente (run 48304689059): dos AMD EPYC 9V74 y un Intel Xeon 6973P-C; 16/64 filas fueron más rápidas en las 3 réplicas para todos los working sets. Cuatro filas tuvo dos regresiones pequeñas en Intel (8 y 512 MiB). Los casos 16/64 reutilizan el primitivo de 4 filas, no kernels dedicados.
- Siguientes puertas: sanitizers y casos límite, comparación en el mismo host contra el kernel llama.cpp fijado, e integración GGUF/operadores con paridad de logits.

### Límites del proyecto

La investigación web, la interfaz de asistente, la recopilación de datasets, el entrenamiento y la generación de imágenes no son entregables del núcleo del runtime. Deben mantenerse separados o como trabajo histórico para no ocultar la misión de RoninCPU.
