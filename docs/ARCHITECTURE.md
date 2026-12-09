# RoninCPU architecture / Arquitectura de RoninCPU

RoninCPU is being built in layers. The diagram distinguishes the implemented experimental kernel layer from components that remain planned.

## System view

```mermaid
flowchart TB
    A["Local CLI / API"] --> B["Runtime lifecycle and scheduler"]
    B --> C["Execution graph"]
    C --> D["Tensor operators"]
    D --> E["Quantized kernel dispatch"]
    E --> F["Scalar reference"]
    E --> G["AVX2 kernels"]
    E --> H["AVX-512 / VNNI kernels"]
    C --> I["KV cache"]
    C --> J["Tokenizer and chat template"]
    K["GGUF reader and mmap"] --> C
    L["CPU feature detection"] --> E
    M["Pinned llama.cpp baseline"] -. "same-host comparison" .-> E
    N["Correctness oracle / GGML parity"] -. "independent validation" .-> E
```

## Current implementation boundary

| Component | State | Notes |
|---|---|---|
| Q4_0 and Q4_K × Q8_K block kernels | Experimental | Scalar and SIMD paths; Q4_K arithmetic has passed an independent GGML oracle on 10,000 randomized valid block pairs. |
| Four-row shared-activation Q4_K kernel | Experimental | Hot-cache A/B measurement only; not yet a full multi-block tensor operator. |
| CPU feature detection and dispatch | Partial | Runtime ISA checks exist in the kernel prototype. |
| Multi-block/multi-row GEMV | In progress | Must be validated on cache-resident and streaming working sets. |
| GGUF reader and mmap TensorViews | Prototype | GGUF v2/v3 metadata, tensor bounds, strict storage-type checks, overlap rejection and direct Q4_K mmap-to-block-major packing; not yet a full model loader. |
| Tensor operators and execution graph | Not implemented | Required before full model execution. |
| KV cache, tokenizer integration and runtime API | Not implemented | Required for a usable local inference runtime. |
| End-to-end model parity and performance | Not implemented | Requires logits parity before speed comparisons are meaningful. |

## Data path

1. Read quantized weights and quantized activations in their native block layouts.
2. Decode packed low-bit values and per-group scale/min metadata inside the kernel.
3. Accumulate integer dot products with scalar or ISA-specific SIMD instructions.
4. Apply block scales and minima and write output accumulators.
5. For multi-row projections, reuse the activation block across multiple output rows to reduce repeated loads.
6. Once tensor operators exist, compose these kernels into a model execution graph and validate intermediate tensors and logits against a pinned reference.

## Benchmark discipline

Kernel-only measurements are not model-inference measurements. Every comparison must record the CPU, ISA, compiler flags, dimensions, quantization, cache/streaming regime, repetitions, median, p90, variance, correctness oracle and checksums. Compare with llama.cpp on the same host before making any external performance claim.

## Castellano

RoninCPU se construye por capas. El diagrama separa la capa experimental de kernels ya existente de los componentes que siguen pendientes.

### Límite actual de implementación

| Componente | Estado | Notas |
|---|---|---|
| Kernels Q4_0 y Q4_K × Q8_K | Experimental | Rutas escalar y SIMD; la aritmética Q4_K pasó una prueba independiente GGML con 10.000 pares de bloques válidos aleatorios. |
| Kernel Q4_K de cuatro filas con activaciones compartidas | Experimental | Medición A/B en caché caliente; todavía no es un operador tensorial multibloque completo. |
| Detección CPU y dispatch | Parcial | El prototipo comprueba las capacidades ISA en tiempo de ejecución. |
| GEMV multifila/multibloque | En curso | Debe validarse con conjuntos residentes en caché y de streaming. |
| Lector GGUF y TensorViews mmap | Prototipo | Metadatos GGUF v2/v3, límites de tensores, tipos estrictos, rechazo de solapamientos y empaquetado directo Q4_K desde mmap a block-major; aún no es un cargador completo. |
| Operadores tensoriales y grafo de ejecución | No implementado | Necesarios para ejecutar modelos completos. |
| KV cache, tokenizer y API runtime | No implementado | Necesarios para una inferencia local utilizable. |
| Paridad y rendimiento integral | No implementado | Se necesita paridad de logits antes de comparar velocidad. |

### Flujo de datos

1. Leer pesos cuantizados y activaciones cuantizadas en sus layouts nativos.
2. Decodificar valores empaquetados y metadatos de escala/mínimo dentro del kernel.
3. Acumular productos enteros mediante instrucciones escalares o SIMD específicas de la ISA.
4. Aplicar escalas y mínimos y escribir los acumuladores de salida.
5. En proyecciones multifila, reutilizar el bloque de activaciones entre varias filas para reducir lecturas repetidas.
6. Cuando existan operadores tensoriales, componer estos kernels en un grafo de ejecución y validar tensores intermedios y logits frente a una referencia fijada.

Las mediciones de kernel no equivalen a mediciones de inferencia integral. Toda comparación debe registrar CPU, ISA, flags, dimensiones, cuantización, régimen de caché/streaming, repeticiones, mediana, p90, varianza, oráculo de corrección y checksums.
