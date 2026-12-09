# RoninCPU

**A CPU inference runtime built from the kernels up.**  
**Un runtime de inferencia CPU construido desde los kernels hacia arriba.**

[English](#english) · [Castellano](#castellano)

## English

RoninCPU is a CPU inference project based on the upstream llama.cpp codebase. We inherit its real-model execution stack and maintain a small set of Ronin CPU patches, each required to beat the upstream implementation in complete-model measurements.

The native kernels and Qwen3.5 experiments remain as research assets and correctness oracles. They are integrated into the production path only when they demonstrate a repeatable end-to-end gain.

### Current evidence — kernel microbenchmarks only

| Prototype | Host | Scalar | Optimized path | Ratio |
|---|---|---:|---:|---:|
| Q4_0 block dot | AMD EPYC 7763 | 14.19 ns/block | AVX2 5.61 ns/block | 2.53× |
| Q4_K × Q8_K block dot | Intel Xeon 6975P-C | 127.871 ns/block | AVX2 19.310 ns; VNNI 18.559 ns | 6.62× / 6.89× |

These are hot-cache microkernel measurements against this project's scalar reference. They are **not** end-to-end inference speedups and do not yet establish an advantage over llama.cpp's optimized kernel. VNNI is only 1.04× faster than AVX2 in the reported Q4_K test.



### New correctness and GEMV evidence — 2026-12-09

The Q4_K × Q8_K scalar, AVX2 and VNNI paths now pass an independent arithmetic oracle adapted from the pinned upstream GGML generic implementation: **10,000 randomized block pairs**, run 48299588931. A four-row shared-activation AVX2 kernel measured 16.3757 ns/output block versus 18.7138 ns for four independent calls (12.5% lower median latency) on an Intel Xeon 6975P-C runner. This remains a hot-cache microbenchmark, not model-level evidence. See [2026 optimization review](docs/RONIN_CPU_2026_OPTIMIZATION_REVIEW.md).

### Multi-row GEMV working-set evidence — 2026-12-09

A three-replica matrix (Actions [48304689059](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48304689059)) tested 4/16/64 rows across 16 KiB, 256 KiB, 8 MiB, 64 MiB and 512 MiB. All 45 cases passed scalar/AVX2/shared-activation parity with matching checksums on two AMD EPYC 9V74 runners (32 MiB L3) and one Intel Xeon 6973P-C (480 MiB L3). Shared activation improved every 16/64-row case; 4-row had two small Intel regressions at 8 MiB and 512 MiB. The 16/64-row cases repeatedly invoke the four-row primitive; they are not separate kernels. This is promising kernel-level evidence, not a universal win or full-model inference result.

See [Q4_K benchmark report](docs/RONIN_CPU_Q4K_VNNI.md) and [frozen benchmark preparation](docs/FROZEN-PREPARATION.md).

### Full-model external baseline — 2026-12-09

A pinned llama.cpp persistent-server run measured Qwen3.5 4B Q4_K_M on an AMD EPYC 7763 runner exposing 4 logical CPUs and 15 GiB RAM. It served **50/50** holdout prompts: llama-bench measured 21.97 prompt tok/s and 9.40 decode tok/s; the persistent holdout measured 2.29 s median TTFT, 18.90 tok/s median prefill, 9.09 tok/s median decode and 11.46 GiB peak RSS. Nine responses reached the 256-token cap. This validates the external baseline harness only; it is **not** a RoninCPU end-to-end result. See the [full-model report](docs/LLAMA_SERVER_FULL_HOLDOUT.md), [run](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48309192609) and [artifact](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48309192609/artifacts/16289397514).

### Mission and engineering rules

- Use llama.cpp as the production execution base; do not duplicate mature runtime subsystems.
- Keep Ronin kernels as candidates and integrate only those that beat the actual upstream operation on complete-model workloads.
- Preserve scalar references and independently validate optimized paths against canonical GGML implementations.
- Detect CPU features at runtime; retain safe fallbacks.
- Benchmark on identical hardware, model hashes, prompts, contexts and thread settings, using a pristine upstream control build.
- Require full-model prefill/decode, TTFT, p50/p95 and peak RSS before accepting a speed claim.
- Publish raw evidence, failures and limitations. Never turn a microbenchmark ratio into a model-level claim.
- Preserve upstream MIT notices in copied files, Ronin notices in original code, and separate third-party/model licenses; see the licensing policy.

### Roadmap

1. **R0 — Kernel correctness:** canonical GGML parity, randomized fixtures and sanitizer checks.
2. **R1 — GEMV:** multi-block/multi-row kernels and cache/streaming benchmarks against llama.cpp.
3. **R2 — GGUF/tensors:** defensive GGUF reader and tensor layer.
4. **R3 — Model execution:** one architecture, intermediate tensor and logits parity.
5. **R4 — Runtime:** CLI/API, scheduler, memory limits and diagnostics.
6. **R5 — End-to-end:** prefill/decode tokens/s, TTFT, latency and RSS on identical workloads.

See [the architecture diagram and implementation boundary](docs/ARCHITECTURE.md), [the bilingual roadmap](docs/ROADMAP.md), the [direct Qwen3.5-4B execution specification](docs/QWEN35_4B_EXECUTION.md), [runtime architecture](docs/RONIN_CPU_RUNTIME.md), and [Q4_K benchmark report](docs/RONIN_CPU_Q4K_VNNI.md).

### Repository map

- runtime/ronin_cpu/ — native CPU kernels
- benchmarks/ — benchmark workloads and fixtures
- tests/ — correctness and contract tests
- configs/ — pinned model and experiment definitions
- docs/ — bilingual architecture, roadmap and evidence

### Licensing

The RoninCPU core is MIT-licensed. The MIT grant applies to the files and components covered by the repository's LICENSE file. Commercial hosted services, managed deployments, support, proprietary orchestration, and separately distributed products may be offered under separate commercial agreements. A commercial agreement cannot retroactively withdraw MIT rights already granted to recipients of MIT-licensed code. Third-party dependencies and model weights retain their own licenses.

See LICENSE and docs/COMMERCIAL-LICENSING.md.

---

## Castellano

RoninCPU es un proyecto de inferencia CPU basado en el código upstream de llama.cpp. Heredamos su stack de ejecución de modelos reales y mantenemos un conjunto pequeño de parches CPU de Ronin; cada uno debe superar a la implementación upstream en mediciones de modelo completo.

Los kernels nativos y los experimentos Qwen3.5 se conservan como activos de investigación y oráculos de corrección. Solo se integran en producción cuando demuestran una mejora end-to-end repetible.

### Evidencia actual — solo microbenchmarks de kernels

| Prototipo | Host | Escalar | Ruta optimizada | Relación |
|---|---|---:|---:|---:|
| Producto por bloque Q4_0 | AMD EPYC 7763 | 14,19 ns/bloque | AVX2 5,61 ns/bloque | 2,53× |
| Producto por bloque Q4_K × Q8_K | Intel Xeon 6975P-C | 127,871 ns/bloque | AVX2 19,310 ns; VNNI 18,559 ns | 6,62× / 6,89× |

Son mediciones de microkernels con datos en caché frente a la referencia escalar del proyecto. **No** son mejoras de inferencia integral ni demuestran todavía una ventaja frente al kernel optimizado de llama.cpp. En la prueba Q4_K publicada, VNNI solo es 1,04× más rápido que AVX2.

### Evidencia GEMV multifila con working sets — 2026-12-09

Una matriz de tres réplicas (Actions [48304689059](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48304689059)) probó 4/16/64 filas con 16 KiB, 256 KiB, 8 MiB, 64 MiB y 512 MiB. Los 45 casos pasaron paridad escalar/AVX2/activaciones compartidas y checksums en dos AMD EPYC 9V74 (L3 32 MiB) y un Intel Xeon 6973P-C (L3 480 MiB). La ruta compartida mejoró todos los casos de 16/64 filas; 4 filas tuvo dos pequeñas regresiones Intel a 8 MiB y 512 MiB. Los casos 16/64 reutilizan el primitivo de cuatro filas; no son kernels separados. Es evidencia prometedora de kernel, no una victoria universal ni inferencia integral.

Consulta el [informe Q4_K](docs/RONIN_CPU_Q4K_VNNI.md) y la [preparación congelada de benchmarks](docs/FROZEN-PREPARATION.md).

### Baseline externo de modelo completo — 2026-12-09

Una ejecución persistente de llama.cpp midió Qwen3.5 4B Q4_K_M en un runner AMD EPYC 7763 con 4 CPU lógicas y 15 GiB de RAM. Sirvió **50/50** prompts del holdout: llama-bench midió 21,97 tok/s de prompt y 9,40 tok/s de decode; el servidor persistente midió 2,29 s de TTFT mediano, 18,90 tok/s de prefill mediano, 9,09 tok/s de decode mediano y 11,46 GiB de RSS máximo. Nueve respuestas alcanzaron el límite de 256 tokens. Esto valida el harness de referencia externa; **no** es todavía un resultado end-to-end de RoninCPU. Consulta el [informe completo](docs/LLAMA_SERVER_FULL_HOLDOUT.md), la [ejecución](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48309192609) y el [artefacto](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48309192609/artifacts/16289397514).

### Misión y reglas de ingeniería

- Usar llama.cpp como base de ejecución de producción; no duplicar subsistemas maduros del runtime.
- Mantener los kernels Ronin como candidatos e integrar solo los que superen a la operación upstream real en cargas de modelo completo.
- Conservar referencias escalares y validar de forma independiente las rutas optimizadas contra implementaciones canónicas de GGML.
- Detectar capacidades de CPU en tiempo de ejecución y conservar rutas alternativas seguras.
- Medir con el mismo hardware, hashes de modelos, prompts, contextos y configuración de hilos.
- Publicar evidencias originales, fallos y limitaciones. Nunca convertir una relación de microbenchmark en una afirmación sobre modelos completos.
- Mantener el núcleo CPU gratuito y abierto bajo licencia MIT. Los servicios comerciales y productos propietarios distribuidos por separado podrán tener condiciones distintas; consulta la política de licencias.

### Hoja de ruta

1. **R0 — Corrección de kernels:** paridad GGML canónica, fixtures aleatorios y sanitizers.
2. **R1 — GEMV:** kernels multibloque/multifila y benchmarks de caché/streaming frente a llama.cpp.
3. **R2 — GGUF/tensores:** lector GGUF v2/v3 y vistas mmap de tensores sin copia integrados; operadores, atención/KV cache y ejecución de una arquitectura pendientes.
4. **R3 — Ejecución de modelos:** una arquitectura, paridad de tensores intermedios y logits.
5. **R4 — Runtime:** CLI/API, planificador, límites de memoria y diagnóstico.
6. **R5 — Inferencia integral:** tokens/s de prefill/decode, TTFT, latencia y RSS con cargas idénticas.

Consulta la [hoja de ruta bilingüe](docs/ROADMAP.md), la [arquitectura del runtime](docs/RONIN_CPU_RUNTIME.md), el [informe Q4_K](docs/RONIN_CPU_Q4K_VNNI.md) y la [preparación congelada de benchmarks](docs/FROZEN-PREPARATION.md).

### Estructura del repositorio

- runtime/ronin_cpu/ — kernels nativos CPU
- benchmarks/ — cargas y fixtures de benchmark
- tests/ — pruebas de corrección y contratos
- configs/ — definiciones fijadas de modelos y experimentos
- docs/ — arquitectura, hoja de ruta y evidencias bilingües

### Licencias

El núcleo de RoninCPU utiliza licencia MIT. La concesión MIT se aplica a los archivos y componentes cubiertos por el archivo LICENSE del repositorio. Los servicios alojados, despliegues gestionados, soporte, orquestación propietaria y productos distribuidos por separado podrán ofrecerse mediante acuerdos comerciales independientes. Un acuerdo comercial no puede retirar retroactivamente los derechos MIT ya concedidos a quienes recibieron código bajo dicha licencia. Las dependencias y los pesos de terceros conservan sus propias licencias.

Consulta LICENSE y docs/COMMERCIAL-LICENSING.md.
