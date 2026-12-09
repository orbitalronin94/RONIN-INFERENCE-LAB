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
- Ronin uses SHA-256 Git object IDs while upstream uses SHA-1. The manual bootstrap will publish a **SHA-256 source snapshot** on `ronin-upstream-base`, with the exact upstream commit recorded in `RONIN_UPSTREAM_PIN.md`; it will not claim to translate upstream history. It has not yet been run.
- No RoninCPU end-to-end speed win over upstream has been accepted. Do not treat kernel measurements as model-level results.

### Evidence we keep—without overclaiming

| Experiment | Recorded result | What it does and does not prove |
|---|---:|---|
| Q4_K × Q8_K scalar vs Ronin AVX2/VNNI | 6.62× / 6.89× | Against Ronin's scalar oracle, not upstream's optimized x86 kernel. |
| Four-row shared-activation microkernel | 12.5% lower median latency | Hot-cache microbenchmark only. |
| Earlier same-host Q4_K projection vs upstream x86 | Ronin was 2.25–2.89× slower | The old block-dot route is rejected as a replacement. |
| Ronin VNNI row kernel vs upstream x86 | About 2.5–3.3× slower on three CPU runners | Direct kernel comparison; reject VNNI despite ISA availability. |
| Prepared full-row V7 synthetic projection | 1.062–1.102× (median 1.078×); independent repeat 1.051–1.083× | Interleaved 4096×4096 Q4_K × Q8_K kernel tests with matching checksums; not full-model throughput. |
| Prepared full-row V7 on one real Qwen3.5 tensor | About 1.046–1.080× | Real Q4_K weights but synthetic Q8_K activations; preparation and cache costs remain. |
| Pinned llama.cpp Qwen3.5-4B full-model baseline | 21.97 prompt tok/s; 9.40 decode tok/s in llama-bench | Historical external baseline only. |
| Native Qwen3.5 decode tournament, best VNNI/4t | 3.06 tok/s vs llama.cpp 10.14 tok/s (0.302×) | Paired 72-token decode harness; native implementation is rejected as the production path. |
| Upstream-integrated VNNI full-model attempt | No throughput result | It stopped at a stale `llama-cli` build target before running A/B; not a performance result. |

### Current integration hypothesis

The prepared full-row V7 path is the only promising kernel candidate so far. Its first prototype uses a full prepared-block representation. The next experiment reduces memory overhead by keeping canonical GGUF Q4_K weights mmap-backed and caching only 16 scale/min bytes per block (11.1% of the Q4_K payload size). That metadata-only sidecar has **not** been benchmarked yet.

The patch keeps upstream's scheduler ABI (`nrows=1`, `nrc=1`), its default AVX2 kernel and generic fallback. It is CPU-only, lifetime-managed by the model's GGML context/buffer collection, and must win a persistent-server full-model A/B before promotion.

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
- [Q4_K prepared metadata sidecar hypothesis](docs/UPSTREAM_Q4K_PREPARED_META_SIDECAR_2026-12-09.md)
- [Measured Q4_K kernel tournament](docs/UPSTREAM_Q4K_HYPOTHESIS_TOURNAMENT_2026-12-09.md)
- [Native Qwen3.5 tournament defeat and profile](docs/QWEN35_NATIVE_DECODE_TOURNAMENT_2026-12-09.md)
- [Manual upstream source snapshot bootstrap](.github/workflows/bootstrap-upstream-base.yml)
- [Paired upstream Q4_K VNNI diagnostic](.github/workflows/benchmark-upstream-q4k-vnni.yml)
- [Paired prepared-metadata full-model A/B](.github/workflows/benchmark-upstream-prepared-q4k.yml)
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
- Ronin usa objetos Git SHA-256 y upstream SHA-1. El bootstrap manual publicará una **instantánea de código fuente SHA-256** en `ronin-upstream-base`, con el commit upstream exacto en `RONIN_UPSTREAM_PIN.md`; no afirmará haber convertido el historial upstream. Todavía no se ha ejecutado.
- Aún no hay una mejora end-to-end de RoninCPU aceptada frente a upstream. Los microbenchmarks no son resultados de modelo completo.

### Evidencia que conservamos, sin inflarla

| Experimento | Resultado registrado | Qué demuestra y qué no |
|---|---:|---|
| Q4_K × Q8_K escalar vs AVX2/VNNI Ronin | 6,62× / 6,89× | Frente al oráculo escalar de Ronin, no frente al kernel x86 optimizado de upstream. |
| Microkernel de cuatro filas y activación compartida | 12,5% menos latencia mediana | Solo microbenchmark en caché caliente. |
| Comparación anterior Q4_K contra upstream x86 en el mismo host | Ronin fue 2,25–2,89× más lento | El antiguo camino block-dot queda descartado como sustituto. |
| Kernel Ronin VNNI frente a upstream x86 | Aproximadamente 2,5–3,3× más lento en tres CPU | Comparación directa de kernels; VNNI se descarta pese a disponer de esa ISA. |
| Proyección sintética V7 full-row preparada | 1,062–1,102× (mediana 1,078×); repetición independiente 1,051–1,083× | Pruebas intercaladas 4096×4096 Q4_K × Q8_K con checksums coincidentes; no es throughput integral. |
| V7 preparado en un tensor Qwen3.5 real | Aproximadamente 1,046–1,080× | Pesos Q4_K reales, pero activaciones Q8_K sintéticas; quedan por cargar los costes de preparación y caché. |
| Baseline de llama.cpp con Qwen3.5-4B completo | 21,97 tok/s de prompt; 9,40 tok/s de decode en llama-bench | Solo baseline externo histórico. |
| Torneo de decode nativo Qwen3.5, mejor VNNI/4h | 3,06 tok/s frente a 10,14 tok/s de llama.cpp (0,302×) | Harness pareado de 72 tokens; la implementación nativa se descarta como ruta de producción. |
| Intento VNNI integrado en upstream a nivel de modelo | Sin resultado de throughput | Se detuvo por un objetivo de compilación `llama-cli` obsoleto antes del A/B; no es un resultado de rendimiento. |

### Hipótesis de integración actual

V7 full-row preparado es el único candidato de kernel prometedor hasta ahora. Su primer prototipo usa una representación de bloques preparada completa. El siguiente experimento reduce el coste de memoria: mantiene los pesos GGUF Q4_K canónicos en mmap y almacena solo 16 bytes de escalas/mínimos por bloque (11,1% del tamaño del payload Q4_K). Esa sidecar de metadatos **todavía no se ha medido**.

El parche conserva el ABI del scheduler upstream (`nrows=1`, `nrc=1`), su kernel AVX2 por defecto y el fallback genérico. Es solo CPU, su ciclo de vida depende del contexto/buffer GGML del modelo y debe ganar un A/B de modelo completo con servidor persistente antes de promocionarse.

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
- [Hipótesis de sidecar de metadatos Q4_K](docs/UPSTREAM_Q4K_PREPARED_META_SIDECAR_2026-12-09.md)
- [Torneo medido de kernels Q4_K](docs/UPSTREAM_Q4K_HYPOTHESIS_TOURNAMENT_2026-12-09.md)
- [Derrota y perfil del torneo nativo Qwen3.5](docs/QWEN35_NATIVE_DECODE_TOURNAMENT_2026-12-09.md)
- [Bootstrap manual de snapshot de código upstream](.github/workflows/bootstrap-upstream-base.yml)
- [Diagnóstico VNNI Q4_K sobre upstream](.github/workflows/benchmark-upstream-q4k-vnni.yml)
- [A/B de modelo completo con metadatos preparados](.github/workflows/benchmark-upstream-prepared-q4k.yml)
- [Roadmap nativo archivado](docs/ROADMAP_NATIVE_ARCHIVE_2026-12-09.md)
- [Arquitectura nativa archivada](docs/ARCHITECTURE_NATIVE_ARCHIVE_2026-12-09.md)

### Licencias

La revisión fijada de llama.cpp tiene licencia MIT. Al copiar archivos se conservan los avisos de copyright y licencia MIT de ggml; el código original de Ronin conserva sus avisos, y las dependencias y pesos tienen licencias independientes.
