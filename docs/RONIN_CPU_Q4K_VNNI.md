# RoninCPU — Q4_K × Q8_K AVX2/VNNI benchmark

> **Updated status (2026-12-09):** The old AVX2/VNNI block-kernel results below are historical microbenchmarks, not speedups over llama.cpp. The current Ronin AVX-512 VNNI row implementation is rejected: a direct three-runner comparison against pinned upstream x86 found it about 2.5× slower. Do not dispatch or integrate it.
>
> The current research candidate is the prepared-scale AVX2 full-row V7 path. Three independent three-runner tournaments measured 1.051×–1.095× warm synthetic projection speed versus upstream, with matching checksums. Preparation costs 3.1–5.4 ms. Memory correction: the full sidecar is 9,699,328 bytes in addition to the 9,437,184-byte mapped tensor; +262,144 was only a size delta. The corrected harness [run 48420237579](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420237579) passed parity on three real Qwen3.5 Q4_K tensors and measured 1.032×–1.115× warm speedup on one Intel Xeon runner (synthetic Q8_K activations). Its full sidecar is 13,639,680 bytes per tensor in addition to the 13,271,040-byte mapped source; +368,640 was only a size delta. A scale-only 16-byte/block sidecar is estimated at 1,474,560 bytes per tensor and is the next optimization to benchmark. The three-runner real-weight repeat [48420739479](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48420739479) beat upstream on all nine comparisons (median 1.067×, range 1.026×–1.289×). The next gate is a scale-only/lower-memory sidecar experiment, then safe cache lifecycle and a paired full-model net speed win before any runtime integration. See [the updated tournament report](UPSTREAM_Q4K_HYPOTHESIS_TOURNAMENT_2026-12-09.md).
>
> **Speed-only rule:** no llama.cpp runtime change is merged unless paired full-model inference is measurably faster without material regression. A kernel-only win is not enough; inconclusive candidates are not merged.

[English](#english) · [Castellano](#castellano)

## English

**Status:** isolated block microkernel prototype; not a GGUF loader or end-to-end runtime.  
**Primary run:** [GitHub Actions 48295252572](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48295252572). Separate AMD AVX2 parity run: [48295282230](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48295282230).  
**Host:** Intel Xeon 6975P-C, 4 logical CPUs, ~15.7 GB RAM, AVX-512F/BW/DQ/VNNI.  
**Workload:** 32 deterministic cache-resident Q4_K/Q8_K block pairs; 200,000 dot products per repetition; three measured repetitions after warmup.

### Results

| Kernel | Median ns/block | p90 ns/block | Blocks/s |
|---|---:|---:|---:|
| Scalar reference | 127.871 | 129.041 | 7.82 million |
| AVX2 | 19.3104 | 19.5848 | 51.79 million |
| AVX-512 VNNI | 18.5590 | 18.5890 | 53.88 million |

- AVX2: **6.62×** over this project's scalar reference.
- AVX-512 VNNI: **6.89×** over this project's scalar reference.
- VNNI vs AVX2: **1.04×** on this host.
- Aggregate checksums matched; VNNI per-case parity passed on the Intel runner and AVX2 per-case parity passed on the separate AMD runner.

### Interpretation and limitations

This prototype targets the Q4_K weight layout paired with Q8_K activations used by the GGML Q4_K vector-dot path. It is more representative of Q4_K_M weights than the earlier Q4_0 experiment.

Independent canonical arithmetic parity is now tested. `runtime/ronin_cpu/q4_k_ggml_reference_test.cpp` adapts the generic `ggml_vec_dot_q4_K_q8_K_generic` from the exact pinned llama.cpp revision and independently unpacks the scales, minima and Q4 nibbles. Run 48299588931 passed **10,000 deterministic randomized valid block pairs** against scalar, AVX2 and VNNI paths on the supported host. This validates block arithmetic for those fixtures; it does not validate tensor scheduling or full model execution.

The benchmark is hot-cache and block-level. A separate four-row A/B test on Intel Xeon 6975P-C measured 18.7138 ns/output block for four independent calls and 16.3757 ns/output block for shared-activation AVX2 (12.5% lower median latency; same checksum; three measured repetitions). It excludes streaming memory traffic, tensor operators, GGUF loading, KV cache, tokenization and full model execution. The 6.89× figure is **not** a model-inference speedup and is not yet a comparison against llama.cpp's optimized kernel.

### Multi-row working-set matrix across three runners (2026-12-09)

The [three-replica Actions matrix 48304689059](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48304689059) measured 4, 16 and 64 output rows at 16 KiB, 256 KiB, 8 MiB, 64 MiB and 512 MiB working sets. Hosts: two AMD EPYC 9V74 runners (32 MiB L3) and one Intel Xeon 6973P-C (480 MiB L3). Small cases looped until at least 65,536 output blocks were measured; each case used one warmup and three timed repetitions. All 45 cases passed scalar/AVX2/shared-activation parity with matching checksums.

Speedup is individual-call latency divided by shared-kernel latency; values above 1 are faster:

| Working set | 4 rows | 16 rows | 64 rows |
|---|---:|---:|---:|
| 16 KiB (L1-sized) | 1.036–1.074× | 1.066–1.087× | 1.049–1.062× |
| 256 KiB (L2-sized) | 1.016–1.065× | 1.024–1.073× | 1.036–1.069× |
| 8 MiB | 0.976–1.064× | 1.026–1.127× | 1.008–1.128× |
| 64 MiB | 1.055–1.111× | 1.075–1.142× | 1.040–1.072× |
| 512 MiB | 0.973–1.055× | 1.067–1.228× | 1.053–1.150× |

The 16- and 64-row workloads were faster in all three replicas for all five working sets. The four-row case had two small regressions on the Intel runner at 8 MiB and 512 MiB. The 64 MiB set fits inside the 480 MiB Intel L3 but exceeds the 32 MiB AMD L3; 512 MiB exceeds all observed L3 sizes. Actual 512 MiB data sets were 540–545 MB.

The 16/64-row cases are not dedicated 16/64-row kernels: they repeatedly invoke the existing four-row shared-activation primitive over larger output-row groups. The result supports evaluating batched use of the four-row primitive, not claiming separate 16/64-row implementations. This is kernel evidence only, not tokens/s or end-to-end inference. Keep the kernel experimental pending sanitizers, more CPU families and a same-host llama.cpp comparison.
### Next gates for the current V7 candidate

1. Run `.github/workflows/benchmark-q4k-real-tensor.yml` on three runners: real Qwen3.5 Q4_K weight tensors, identical deterministic Q8_K activations, parity and interleaved A/B.
2. If the real-weight projection gate wins, prove a bounded per-tensor cache with safe model-unload invalidation, ASan/UBSan, non-AVX2 fallback and explicit memory cap.
3. Only then create an isolated llama.cpp patch and run paired complete-model prefill/decode, tokens/s, TTFT, p50/p95, load/cold-start and peak RSS.
4. Merge nothing unless the complete model is faster net of preparation, cache and memory costs. If any gate loses or is inconclusive, delete the candidate and keep upstream unchanged.

---

## Castellano

**Estado:** prototipo aislado de microkernel por bloques; no es un lector GGUF ni un runtime integral.  
**Ejecución principal:** [GitHub Actions 48295252572](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48295252572). Ejecución independiente de paridad AVX2 en AMD: [48295282230](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48295282230).  
**Host:** Intel Xeon 6975P-C, 4 CPU lógicas, ~15,7 GB RAM, AVX-512F/BW/DQ/VNNI.  
**Carga:** 32 pares de bloques Q4_K/Q8_K deterministas residentes en caché; 200.000 productos por repetición; tres repeticiones medidas tras calentamiento.

### Resultados

| Kernel | Mediana ns/bloque | p90 ns/bloque | Bloques/s |
|---|---:|---:|---:|
| Referencia escalar | 127,871 | 129,041 | 7,82 millones |
| AVX2 | 19,3104 | 19,5848 | 51,79 millones |
| AVX-512 VNNI | 18,5590 | 18,5890 | 53,88 millones |

- AVX2: **6,62×** frente a la referencia escalar del proyecto.
- AVX-512 VNNI: **6,89×** frente a la referencia escalar del proyecto.
- VNNI frente a AVX2: **1,04×** en este host.
- Coincidieron los checksums agregados; pasó la paridad VNNI por caso en Intel y la paridad AVX2 por caso en el runner AMD independiente.

### Interpretación y limitaciones

El prototipo utiliza el layout de pesos Q4_K emparejado con activaciones Q8_K de la ruta de producto vectorial Q4_K de GGML. Es más representativo de pesos Q4_K_M que el experimento Q4_0 anterior.

La paridad aritmética canónica ya cuenta con una prueba independiente. `runtime/ronin_cpu/q4_k_ggml_reference_test.cpp` adapta `ggml_vec_dot_q4_K_q8_K_generic` de la revisión exacta de llama.cpp fijada y desempaqueta escalas, mínimos y nibbles Q4 de forma independiente. La ejecución 48299588931 superó **10.000 pares de bloques válidos aleatorios deterministas** frente a las rutas escalar, AVX2 y VNNI en el host compatible. Esto valida la aritmética de bloques en esos fixtures; no valida la planificación de tensores ni la ejecución integral del modelo.

El benchmark principal es de bloques y con datos en caché. En una prueba A/B independiente de cuatro filas en Intel Xeon 6975P-C, cuatro llamadas separadas midieron 18,7138 ns/bloque de salida y AVX2 compartiendo activaciones midió 16,3757 ns/bloque (12,5% menos latencia mediana; mismo checksum; tres repeticiones medidas). Siguen pendientes el tráfico de memoria streaming, operadores tensoriales, carga GGUF, KV cache, tokenización y ejecución integral del modelo. La cifra 6,89× **no es una mejora de velocidad de inferencia** ni una comparación contra el kernel optimizado de llama.cpp.

### Matriz multifila de working sets en tres runners (2026-12-09)

La [matriz de Actions en tres réplicas 48304689059](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48304689059) midió 4, 16 y 64 filas con working sets de 16 KiB, 256 KiB, 8 MiB, 64 MiB y 512 MiB. Hosts: dos runners AMD EPYC 9V74 (L3 32 MiB) y un Intel Xeon 6973P-C (L3 480 MiB). Los casos pequeños se repitieron hasta medir al menos 65.536 bloques de salida; cada caso usó un calentamiento y tres repeticiones medidas. Los 45 casos pasaron paridad escalar/AVX2/activaciones compartidas con checksums coincidentes.

La aceleración es latencia de llamadas individuales dividida por latencia del kernel compartido; valores superiores a 1 son más rápidos:

| Working set | 4 filas | 16 filas | 64 filas |
|---|---:|---:|---:|
| 16 KiB (tamaño L1) | 1,036–1,074× | 1,066–1,087× | 1,049–1,062× |
| 256 KiB (tamaño L2) | 1,016–1,065× | 1,024–1,073× | 1,036–1,069× |
| 8 MiB | 0,976–1,064× | 1,026–1,127× | 1,008–1,128× |
| 64 MiB | 1,055–1,111× | 1,075–1,142× | 1,040–1,072× |
| 512 MiB | 0,973–1,055× | 1,067–1,228× | 1,053–1,150× |

Las cargas de 16 y 64 filas fueron más rápidas en las tres réplicas y en los cinco working sets. El caso de cuatro filas tuvo dos pequeñas regresiones en Intel, a 8 MiB y 512 MiB. Los 64 MiB caben en la L3 Intel de 480 MiB pero superan la AMD de 32 MiB; 512 MiB supera todas las L3 observadas. Los datasets reales de 512 MiB ocuparon 540–545 MB.

Los casos de 16/64 filas no son kernels dedicados: invocan repetidamente el primitivo existente de cuatro filas con activaciones compartidas sobre grupos mayores. El resultado apoya evaluar el uso por lotes del primitivo de cuatro filas, no afirmar implementaciones separadas de 16/64 filas. Es evidencia de kernel, no tokens/s ni inferencia integral. Mantener el kernel experimental hasta completar sanitizers, más familias de CPU y comparación en el mismo host contra llama.cpp.
### Siguientes puertas

1. Añadir sanitizers, fixtures de casos límite y repeticiones independientes de la prueba GGML.
2. Comparación en el mismo host contra Q4_K × Q8_K de llama.cpp fijado.
3. Integración mínima GGUF/operadores y paridad de logits.
4. Prefill/decode integral, tokens/s, TTFT, latencia total y RSS máximo.
