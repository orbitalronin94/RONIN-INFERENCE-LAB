# RoninCPU architecture / Arquitectura de RoninCPU

**Architecture decision, 2026-12-09:** upstream llama.cpp is the production execution base. Ronin is a compact patch set for CPU performance, not a second runtime.

## System view

```mermaid
flowchart TB
    A["CLI / Server / API — upstream"] --> B["Tokenizer, templates, sampling — upstream"]
    B --> C["Model loader + GGUF + mmap — upstream"]
    C --> D["Model architecture + execution graph — upstream"]
    D --> E["Scheduler / KV cache / recurrent state — upstream"]
    D --> F["GGML tensor operations"]
    F --> G["Upstream CPU kernels — correctness control + fallback"]
    F --> H["Ronin CPU patch — only after paired win"]
    H --> I["Scalar oracle + parity tests"]
    J["Pinned pristine upstream build"] -. "same-host A/B control" .-> H
    K["Full-model holdout + latency + RSS"] --> J
    K --> H
```

## Boundary of ownership

| Subsystem | Production owner | Ronin policy |
|---|---|---|
| GGUF parsing, tensor registry, mmap | Upstream | Do not maintain a parallel loader. |
| Tokenizer, BPE, chat templates | Upstream | Reuse exact upstream model metadata and tokenization. |
| Architecture implementations / graph | Upstream | Keep model graph and operator semantics unchanged. |
| Attention, GQA, DeltaNet state, KV cache | Upstream | Reuse upstream lifecycle and cache management. |
| Scheduler, batching, sampling, stop rules | Upstream | Do not clone runtime orchestration. |
| CLI, server, metrics and diagnostics | Upstream | Keep interface compatibility. |
| Quantized CPU kernels / dispatch | Upstream baseline + Ronin candidate | Replace only a measured hot operation; retain upstream fallback. |
| Benchmarking and correctness | Shared harness | Same build conditions, model, prompts, CPU and thread count. |

## Ronin research that remains useful

The native implementation is retained as a research and oracle track:
- scalar/SIMD Q4_K × Q8_K kernels and randomized arithmetic oracle;
- Q4_K full-row GEMV and activation reuse experiments;
- direct-mmap weight preparation and prepared-weight layout experiments;
- Qwen3.5-4B model inspection, zero-copy tensor registry and hybrid forward prototype.

These components are not automatically the production runtime. A candidate must be adapted to upstream's actual GGML operation boundary and beat the upstream kernel selected on the same host. Experimental code must not become a second loader, scheduler, graph engine or server.

## First integration target

**Qwen3.5-4B Q4_K_M**, pinned to:
- repository: `ggml-org/Qwen3.5-4B-GGUF`;
- revision: `8d43d97`;
- file: `Qwen3.5-4B-Q4_K_M.gguf`;
- SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.

Starting upstream control commit:
`756aea708a097e27c1aa437c4f1a2059c592ab8a`.

First candidate: real-weight Q4_K full-row GEMV. Inspect upstream's current dispatch and CPU kernel for the precise shape and ISA. Integrate one patch at the GGML CPU operation boundary. Keep upstream's implementation as the default fallback.

## Performance contract

A candidate is accepted only when all of the following are satisfied:
1. Pristine upstream and patched builds come from the same upstream SHA and toolchain.
2. Same model bytes, prompt order, context, sampling, output limit and thread count.
3. Tensor/logit or generated-token correctness is demonstrated at an explicit tolerance.
4. Cold preparation cost, warm latency, extra allocations and peak RSS are included.
5. The 50-prompt full-model holdout completes on both variants.
6. Prefill/decode tok/s, TTFT, p50/p95 latency and peak RSS are reported.
7. Use at least five interleaved repetitions after warmup for an initial full-model signal; repeat independent runs and report pair-level variance. Repeat on three runners before making a general CPU claim. There is no minimum percentage threshold: any positive, repeatable net gain can qualify, even below 1%, provided correctness/parity holds and all metric regressions and RSS costs are disclosed.

Microkernel speedups are diagnostic, not release criteria. A faster kernel that does not make full-model inference faster is rejected.

## License and upstream hygiene

The selected upstream revision is MIT-licensed. Preserve the ggml authors' copyright and MIT license text for all copied upstream files. Preserve Ronin notices for Ronin-authored code and track other dependencies and model-weight licenses separately. Maintain a source-revision map for every imported or modified upstream file.

---

## Castellano

**Decisión de arquitectura, 2026-12-09:** llama.cpp upstream será la base de ejecución de producción. Ronin será un conjunto compacto de parches CPU, no un segundo runtime.

### Qué pertenece a upstream

GGUF y mmap, tokenizer/BPE, plantillas de chat, arquitecturas, grafo GGML, atención/GQA/DeltaNet, KV cache y estado recurrente, scheduler, batching, sampling, CLI/servidor, métricas y diagnóstico. No duplicamos esos subsistemas.

### Qué conserva Ronin

Los kernels Q4_K × Q8_K y sus oráculos, GEMV full-row, reutilización de activaciones, preparación directa desde mmap y el prototipo nativo Qwen3.5 permanecen como investigación y posibles candidatos. No pasan al camino de producción hasta que superen a la operación upstream real, no a una referencia escalar propia.

### Primera integración

Qwen3.5-4B Q4_K_M, revisión `8d43d97`, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`, sobre upstream `756aea708a097e27c1aa437c4f1a2059c592ab8a`.

El primer candidato será GEMV Q4_K full-row con pesos reales. Se inspeccionará el dispatch GGML seleccionado por upstream para esa forma e ISA y se integrará un solo parche en esa frontera. El kernel upstream seguirá disponible como fallback.

### Regla de rendimiento

Una mejora solo se acepta si compila desde el mismo upstream, mantiene corrección dentro de tolerancias explícitas, pasa el holdout de 50 prompts y mejora inferencia integral. Se registran preparación en frío, rendimiento caliente, prefill/decode, TTFT, p50/p95 y RSS máximo. Microbenchmarks aislados no son criterio de lanzamiento.

### Licencias

La revisión seleccionada de upstream es MIT. Se conservan los avisos de copyright y licencia MIT de ggml en los archivos copiados, los avisos de Ronin en código propio y las licencias independientes de dependencias y pesos. Cada archivo importado o modificado debe señalar su revisión de origen.
