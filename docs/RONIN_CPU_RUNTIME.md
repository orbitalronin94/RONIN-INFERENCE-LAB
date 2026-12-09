# RoninCPU — Runtime architecture / Arquitectura del runtime

[English](#english) · [Castellano](#castellano)

## English

**Status:** experimental kernel lab, not yet a complete model inference runtime.  
**Initial target:** x86-64 CPU; GitHub-hosted 4-vCPU/16-GB runners are the constrained CI and measurement environment.  
**External baseline:** pinned llama.cpp on the same host, model artifact/hash, prompt, context, thread count and build conditions.

### Design principles

1. Optimize data movement, not only arithmetic throughput. Measure bandwidth and cache behavior.
2. Fuse dequantization with compute where possible; avoid full FP16/FP32 weight materialization.
3. Keep scalar, AVX2 and AVX-512/VNNI paths distinct; dispatch only after runtime feature detection.
4. Validate independently against canonical GGML/llama.cpp code. Agreement with our scalar path alone is insufficient.
5. Keep quantization families distinct. Ternary kernels require compatible ternary weights and do not automatically accelerate Q4_K.
6. Measure break-even points for KV quantization, prefetch, prefix reuse and speculative decoding.

### Kernel status

- Q4_0 block dot: scalar and SIMD prototypes; controlled AVX2 result documented in RONIN_CPU_KERNEL_BASELINE.md.
- Q4_K × Q8_K block dot: scalar, AVX2 and runtime-dispatched AVX-512 VNNI prototype; measurements in RONIN_CPU_Q4K_VNNI.md.
- Current Q4_K result: AVX2 6.62× and VNNI 6.89× over the project's scalar microbenchmark on one Intel host; VNNI is only 1.04× over AVX2.
- Independent GGML reference gate: PASS on 10,000 deterministic randomized Q4_K × Q8_K block pairs (Actions run 48299588931).
- Multi-row AVX2 shared-activation matrix (run 48304689059): 4/16/64 rows across 16 KiB–512 MiB on three runners. Batches of 16/64 rows were faster in all replicas (1.008–1.228×); four rows had two small Intel regressions. The 16/64-row cases repeatedly invoke the four-row primitive, not dedicated kernels. CPU/working-set dependent; kernel-only.
- These are block microbenchmarks, not end-to-end inference or a measured advantage over the optimized upstream GGML kernel.
- Same-host pinned upstream comparison (Actions 48359569709, 31 repetitions): AVX2 full-row v5 with scale shuffle was 6.3–8.2% slower than GGML on two AMD EPYC 9V74 replicas; the FP16-table v3 path was 1.9% faster on one Intel Xeon 6975P-C replica (small margin, not a general win). All candidates passed GGML generic-oracle parity and checksum checks.
- The result is CPU-dependent: v5 was 8–12% faster than v3 on AMD, while v3 was about 5% faster than v5 on Intel. The experimental vendor selector (AMD → v5, otherwise → v3) passed three more runners (Actions 48360084796, 31 repetitions): it was 0.2% behind GGML on Intel Xeon 6975P-C, 1.6% behind on Intel Xeon 8370C, and 9.1% behind on AMD EPYC 9V74. This is a lab heuristic, not a global win or full-runtime dispatch.
- The tested full-row AVX-512 VNNI candidate was 2.3–2.4× slower than GGML where available. The experimental Q4_K selector now prefers AVX2 when available; VNNI remains a fallback experiment. The full-K four-row Q8-sharing candidate was 18–33% slower than the best one-row fused path and was discarded (Actions 48358918053).

### Implementation sequence

**R0 — Correctness laboratory:** randomized quantization fixtures; direct GGML reference parity; sanitizers; fallback tests.

**R1 — Multi-block/multi-row GEMV:** L1/L2/LLC/512 MiB working-set matrix completed on three runners (run 48304689059). Same-host upstream comparison is now measured (run 48357647436); the best AVX2 fused-row path is near parity on one Intel runner but remains 9–14% behind on two EPYC replicas. Real GGUF layer tests and model-level integration remain pending.

**R2 — GGUF and tensor layer:** GGUF v2/v3 metadata/tensor-descriptor reader (PR #25) and read-only mmap/zero-copy tensor views (PR #26) are integrated. The reader now checks tensor bounds, alignment, checked byte-size arithmetic, rejects unsupported storage types and overlapping payload ranges. A Q4_K TensorView adapter packs directly from mmap to block-major storage. On the pinned Qwen3.5-4B Q4_K_M artifact, direct packing beat materialize+pack by 2.1× for the 358 MB embedding tensor and 8.0–9.8× for a 13.3 MB FFN projection on three 4-vCPU EPYC runners (Actions 48340901696); this is a loader-path result, not inference throughput. Full automatic model loading, tensor operators, tokenizer/chat template, attention/KV cache and an architecture-specific forward pass remain pending.

**R3 — Minimal model execution:** select one architecture; implement embeddings, normalization, positional encoding, attention, KV cache, MLP and output projection; compare intermediate tensors and final logits.

**R4 — Runtime interface:** local CLI/API, model lifecycle, bounded memory, thread policy, cancellation, tokenizer/chat-template support and diagnostics.

**R5 — End-to-end validation:** same model hash and host against pinned llama.cpp; report load, prefill/decode tokens/s, TTFT, total latency, peak RSS and output parity.

### Research directions

- T-SAR (DATE 2026): ternary CPU inference with SIMD-register-resident lookup generation. Its gains apply to its ternary path, not automatically to Q4_K. https://doi.org/10.23919/DATE69613.2026.11539096
- FairyFuse (2026): AVX-512 fusion for a widely-linear ternary layer; reported results are specific to its model and hardware. https://arxiv.org/abs/2604.20913
- I/O for LLM Inference survey (2026): roofline-guided analysis of weight, KV and activation movement. https://link.springer.com/article/10.1007/s10462-026-11651-1

### Promotion gate

Only describe RoninCPU as faster than a baseline after end-to-end comparisons show improved decode tokens/s and/or TTFT on the same host and model artifact/hash, with identical prompt/context/thread settings and acceptable output parity and stability. Always label kernel-only speedups as kernel-only.

---

## Castellano

**Estado:** laboratorio experimental de kernels; todavía no es un runtime completo de inferencia.  
**Objetivo inicial:** CPU x86-64; runners de GitHub de 4 vCPU/16 GB como entorno limitado de CI y medición.  
**Referencia externa:** llama.cpp fijado en el mismo host, artefacto/hash del modelo, prompt, contexto, hilos y condiciones de compilación.

### Principios de diseño

1. Optimizar el movimiento de datos, no solo el rendimiento aritmético. Medir ancho de banda y comportamiento de caché.
2. Fusionar dequantización y cálculo cuando sea posible; evitar materializar todos los pesos en FP16/FP32.
3. Mantener separadas las rutas escalar, AVX2 y AVX-512/VNNI; seleccionar solo tras detectar capacidades en tiempo de ejecución.
4. Validar de forma independiente contra código canónico GGML/llama.cpp. Coincidir con nuestra ruta escalar no basta.
5. Separar familias de cuantización. Los kernels ternarios necesitan pesos ternarios compatibles y no aceleran automáticamente Q4_K.
6. Medir puntos de equilibrio para cuantización KV, prefetch, reutilización de prefijos y decodificación especulativa.

### Estado de los kernels

- Producto por bloque Q4_0: prototipos escalar y SIMD; resultado AVX2 controlado en RONIN_CPU_KERNEL_BASELINE.md.
- Producto por bloque Q4_K × Q8_K: prototipo escalar, AVX2 y AVX-512 VNNI con selección en tiempo de ejecución; mediciones en RONIN_CPU_Q4K_VNNI.md.
- Resultado Q4_K actual: AVX2 6,62× y VNNI 6,89× frente al microbenchmark escalar del proyecto en un host Intel; VNNI solo supera AVX2 por 1,04×.
- La puerta de referencia GGML independiente pasó en 10.000 pares de bloques Q4_K × Q8_K aleatorios (Actions run 48299588931).
- Matriz AVX2 de activaciones compartidas (run 48304689059): 4/16/64 filas y conjuntos de 16 KiB–512 MiB en tres runners. Los lotes de 16/64 filas fueron más rápidos en las tres réplicas (1,008–1,228×); cuatro filas tuvo dos regresiones pequeñas en Intel. Los casos 16/64 reutilizan el primitivo de cuatro filas, no son kernels dedicados. Dependiente de CPU/working set; solo microbenchmark.
- Son microbenchmarks por bloques, no inferencia integral ni una ventaja medida frente al kernel GGML upstream optimizado.
- Comparación en el mismo host contra GGML fijado (Actions 48359569709, 31 repeticiones): AVX2 full-row v5 con scale-shuffle fue un 6,3–8,2% más lento que GGML en dos réplicas AMD EPYC 9V74; la ruta FP16-table v3 fue un 1,9% más rápida en una réplica Intel Xeon 6975P-C (margen pequeño, no victoria general). Todos los candidatos pasaron la paridad con el oráculo genérico GGML y los checksums.
- El resultado depende de la CPU: v5 fue un 8–12% más rápido que v3 en AMD, mientras v3 fue aproximadamente un 5% más rápido que v5 en Intel. El selector experimental por fabricante (AMD → v5; resto → v3) pasó tres runners adicionales (Actions 48360084796, 31 repeticiones): quedó un 0,2% por detrás de GGML en Intel Xeon 6975P-C, un 1,6% por detrás en Intel Xeon 8370C y un 9,1% por detrás en AMD EPYC 9V74. Es una heurística de laboratorio, no una victoria global ni dispatch del runtime completo.
- El candidato full-row AVX-512 VNNI fue 2,3–2,4× más lento que GGML donde estuvo disponible. El selector Q4_K experimental prefiere AVX2 cuando está disponible; VNNI queda como experimento/fallback. El kernel full-K de cuatro filas con reutilización Q8 fue un 18–33% más lento que la mejor ruta full-row y se descartó (Actions 48358918053).

### Secuencia de implementación

**R0 — Laboratorio de corrección:** fixtures aleatorios de cuantización; paridad directa con referencia GGML; sanitizers; pruebas de fallback.

**R1 — GEMV multibloque/multifila:** matriz de working sets L1/L2/LLC/512 MiB completada en tres runners (run 48304689059). La comparación en el mismo host contra upstream ya está medida (run 48357647436); el mejor AVX2 full-row queda cerca de la paridad en un runner Intel, pero aún pierde 9–14% en dos réplicas EPYC. Siguen pendientes pruebas con capas GGUF reales e integración a nivel de modelo.

**R2 — GGUF y capa tensorial:** lector GGUF v2/v3 de metadatos/descriptores (PR #25) y vistas mmap de solo lectura/sin copia (PR #26) integrados. El lector comprueba límites, alineación y overflow en el cálculo de bytes, y rechaza tipos de almacenamiento desconocidos y rangos de payload solapados. Un adaptador Q4_K TensorView empaqueta directamente desde mmap a block-major. En el artefacto fijado Qwen3.5-4B Q4_K_M, el empaquetado directo superó a materializar+empaquetar 2,1× en el embedding de 358 MB y 8,0–9,8× en una proyección FFN de 13,3 MB, en tres runners EPYC de 4 vCPU (Actions 48340901696); es un resultado de la ruta de carga, no de throughput de inferencia. Siguen pendientes la carga automática completa, operadores tensoriales, tokenizer/chat template, atención/KV cache y el forward pass de una arquitectura.

**R3 — Ejecución mínima de modelos:** elegir una arquitectura; implementar embeddings, normalización, codificación posicional, atención, KV cache, MLP y proyección de salida; comparar tensores intermedios y logits finales.

**R4 — Interfaz runtime:** CLI/API local, ciclo de vida del modelo, memoria acotada, política de hilos, cancelación, soporte tokenizer/chat template y diagnóstico.

**R5 — Validación integral:** mismo hash de modelo y host frente a llama.cpp fijado; informar carga, tokens/s prefill/decode, TTFT, latencia total, RSS máximo y paridad de salida.

### Líneas de investigación

- T-SAR (DATE 2026): inferencia CPU ternaria con generación de lookup residente en registros SIMD. Sus mejoras corresponden a su ruta ternaria, no automáticamente a Q4_K. https://doi.org/10.23919/DATE69613.2026.11539096
- FairyFuse (2026): fusión AVX-512 para una capa ternaria ampliamente lineal; los resultados publicados dependen de su modelo y hardware. https://arxiv.org/abs/2604.20913
- Encuesta I/O for LLM Inference (2026): análisis roofline del movimiento de pesos, KV y activaciones. https://link.springer.com/article/10.1007/s10462-026-11651-1

### Criterio de promoción

Solo describiremos RoninCPU como más rápido que una referencia cuando las comparaciones integrales demuestren más tokens/s de decode y/o mejor TTFT con el mismo host y artefacto/hash del modelo, idénticos prompt/contexto/hilos y paridad y estabilidad aceptables. Las mejoras exclusivas de kernels siempre se etiquetarán como tales.


**Full-model baseline:** persistent llama-server workflow for four pinned GGUF candidates is merged (PR #24); main Actions run 48308553999 is in progress. This measures llama.cpp, not RoninCPU model execution.