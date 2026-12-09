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

### Next gates

1. Add sanitizers, edge-case fixtures and independent repetitions of the GGML oracle.
2. Multi-block/multi-row GEMV with L1/L2/LLC-resident and streaming working sets.
3. Same-host comparison against pinned llama.cpp Q4_K × Q8_K.
4. Minimal GGUF/operator integration and logits parity.
5. End-to-end prefill/decode tokens/s, TTFT, total latency and peak RSS.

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

### Siguientes puertas

1. Añadir sanitizers, fixtures de casos límite y repeticiones independientes de la prueba GGML.
2. GEMV multibloque/multifila con conjuntos L1/L2/LLC y streaming.
3. Comparación en el mismo host contra Q4_K × Q8_K de llama.cpp fijado.
4. Integración mínima GGUF/operadores y paridad de logits.
5. Prefill/decode integral, tokens/s, TTFT, latencia total y RSS máximo.


### Matriz de working sets y dependencia de CPU

La prueba ampliada 48304689059 ejecutó 4/16/64 filas con conjuntos de 16 KiB, 256 KiB, 8 MiB, 64 MiB y 512 MiB en tres runners independientes (dos AMD EPYC 9V74, L3 de 32 MiB; un Intel Xeon 6973P-C, L3 de 480 MiB). Se midieron al menos 65.536 bloques de salida por caso, con una pasada de calentamiento y tres repeticiones. La paridad escalar/AVX2/compartida y los checksums coincidieron en todos los casos.

La variante compartida fue consistentemente más rápida para 16 y 64 filas en las tres réplicas; el speedup mediano/rango fue 1,026–1,228× para 16 filas y 1,008–1,150× para 64 filas según el tamaño de trabajo. Para 4 filas hubo dos pequeñas regresiones en el Intel 6973P-C (8 MiB y 512 MiB). El resultado de 64 MiB también cambia según la caché: cabe en los 480 MiB L3 del Intel, pero excede los 32 MiB L3 de los AMD.

Esto no convierte al kernel en una optimización universal. Una medición anterior en Intel Xeon 8573C (L3 260 MiB) mostró pérdidas en un conjunto de 64 MiB. La decisión de dispatch debe esperar más réplicas Intel, sanitizers y una comparación de inferencia completa. El kernel de cuatro filas sigue siendo experimental; no se atribuye ninguna mejora de tokens/s.


Implementation detail: the 16- and 64-row cases are not dedicated 16/64-row kernels; they repeatedly invoke the existing four-row shared-activation kernel over larger output-row groups. The measured gain therefore supports evaluating batched use of the 4-row primitive, not claiming a separate 16/64-row implementation.