# RoninCPU — Q4_K × Q8_K AVX2/VNNI benchmark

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

### Multi-row working-set matrix (2026-12-09)

[Three-runner Actions matrix 48304407580](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48304407580) measured 4, 16 and 64 output rows over 16 KiB, 256 KiB, 8 MiB, 64 MiB and 512 MiB working sets. The three hosts were AMD EPYC 9V45 (32 MiB L3), AMD EPYC 9V74 (32 MiB L3) and Intel Xeon 6975P-C (480 MiB L3). All 45 cases passed scalar/AVX2/shared-activation parity with matching checksums.

| Working set | Shared/individual speedup range | Interpretation |
|---|---:|---|
| 16 KiB | 0.614–1.072× | Very small cases are timing-sensitive; one 64-row case regressed |
| 256 KiB | 1.001–1.112× | Small, mostly positive gains |
| 8 MiB | 0.993–1.079× | Near parity to modest gains |
| 64 MiB | 0.897–1.117× | Host-dependent; one 4-row case regressed |
| 512 MiB | 1.023–1.215× | Positive on all nine host/row combinations; actual data sets 540–545 MB |

The 512 MiB set exceeds the observed LLC on all three runners, including the 480 MiB Xeon LLC, but only narrowly on that host. It is a large sequential working-set scan, not a fully random DRAM benchmark. The shared-activation path therefore looks promising for larger working sets, but it is not a universal win across every cache tier or shape. No kernel promotion should be based on this alone.

### Next gates

1. Add sanitizers, edge-case fixtures and independent repetitions of the GGML oracle.
2. Same-host comparison against pinned llama.cpp Q4_K × Q8_K.
3. Minimal GGUF/operator integration and logits parity.
4. End-to-end prefill/decode tokens/s, TTFT, total latency and peak RSS.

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

### Matriz de working sets multifila (2026-12-09)

La [matriz de Actions en tres runners 48304407580](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48304407580) midió 4, 16 y 64 filas sobre working sets de 16 KiB, 256 KiB, 8 MiB, 64 MiB y 512 MiB. Los tres hosts fueron AMD EPYC 9V45 (L3 32 MiB), AMD EPYC 9V74 (L3 32 MiB) e Intel Xeon 6975P-C (L3 480 MiB). Los 45 casos pasaron paridad escalar/AVX2/activaciones compartidas con checksums coincidentes.

| Working set | Rango de aceleración compartido/individual | Interpretación |
|---|---:|---|
| 16 KiB | 0,614–1,072× | Casos muy pequeños sensibles al ruido; un caso de 64 filas regresó |
| 256 KiB | 1,001–1,112× | Ganancias pequeñas, mayoritariamente positivas |
| 8 MiB | 0,993–1,079× | De paridad a mejoras moderadas |
| 64 MiB | 0,897–1,117× | Depende del host; regresó un caso de 4 filas |
| 512 MiB | 1,023–1,215× | Positivo en las nueve combinaciones host/filas; datasets reales de 540–545 MB |

El conjunto de 512 MiB supera la LLC observada en los tres runners, incluida la LLC de 480 MiB del Xeon, aunque por poco en ese host. Es un recorrido secuencial con working set grande, no un benchmark DRAM completamente aleatorio. La ruta de activaciones compartidas parece prometedora para conjuntos grandes, pero no gana en todas las cachés ni formas. Esta evidencia por sí sola no justifica promocionar el kernel.

### Siguientes puertas

1. Añadir sanitizers, fixtures de casos límite y repeticiones independientes de la prueba GGML.
2. Comparación en el mismo host contra Q4_K × Q8_K de llama.cpp fijado.
3. Integración mínima GGUF/operadores y paridad de logits.
4. Prefill/decode integral, tokens/s, TTFT, latencia total y RSS máximo.


### Second independent working-set matrix (run 48304689059)

A second three-runner matrix was executed after stabilizing small-set timings to a minimum of 65,536 output blocks per measurement. Each case used one warmup and three timed repetitions. Hosts: two AMD EPYC 9V74 runners (32 MiB L3) and one Intel Xeon 6973P-C runner (480 MiB L3). All 45 cases passed scalar/AVX2/shared parity with matching checksums.

Speedup is individual-call latency divided by shared-kernel latency; values above 1 are faster:

| Working set | 4 rows | 16 rows | 64 rows |
|---|---:|---:|---:|
| 16 KiB | 1.036–1.074× | 1.066–1.087× | 1.049–1.062× |
| 256 KiB | 1.016–1.065× | 1.024–1.073× | 1.036–1.069× |
| 8 MiB | 0.976–1.064× | 1.026–1.127× | 1.008–1.128× |
| 64 MiB | 1.055–1.111× | 1.075–1.142× | 1.040–1.072× |
| 512 MiB | 0.973–1.055× | 1.067–1.228× | 1.053–1.150× |

In this sample, the 16- and 64-row workloads were faster in all three replicas across every working set. Four rows had small regressions on the Intel Xeon 6973P-C at 8 MiB and 512 MiB. The largest gains appeared with 16/64 rows at 512 MiB. The 64 MiB set fits inside the Intel's 480 MiB L3 but exceeds the AMD hosts' 32 MiB L3; 512 MiB exceeds all observed L3 sizes.

The 16/64-row cases repeatedly invoke the existing four-row primitive; they are not dedicated 16/64-row kernels. This run supports further investigation of batched use, not a universal dispatch rule. Combined with the earlier Xeon 8573C and AMD 9V45 results, the optimization remains CPU-SKU- and working-set-dependent. It is still a kernel microbenchmark, not model tokens/s.
