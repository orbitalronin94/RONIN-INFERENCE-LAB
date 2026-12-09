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

However, matching our scalar reference does not independently prove canonical GGML layout and correction parity. Direct comparison with upstream ggml_vec_dot_q4_K_q8_K and reference fixtures is still required.

The benchmark is hot-cache and block-level. It excludes multi-block scheduling, multiple output rows, full memory traffic, tensor operators, GGUF loading, KV cache, tokenization and model execution. The 6.89× figure is **not** a model-inference speedup and is not yet a comparison against llama.cpp's optimized kernel.

### Next gates

1. Direct parity against canonical GGML with randomized and edge-case fixtures.
2. Multi-block/multi-row GEMV with cache-resident, cache-thrashing and streaming working sets.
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

Sin embargo, coincidir con nuestra referencia escalar no demuestra de forma independiente la paridad de layouts y correcciones con GGML canónico. Sigue siendo necesaria la comparación directa con ggml_vec_dot_q4_K_q8_K upstream y fixtures de referencia.

El benchmark es de bloques y con datos en caché. Excluye planificación multibloque, varias filas de salida, tráfico completo de memoria, operadores tensoriales, carga GGUF, KV cache, tokenización y ejecución del modelo. La cifra 6,89× **no es una mejora de velocidad de inferencia** ni una comparación contra el kernel optimizado de llama.cpp.

### Siguientes puertas

1. Paridad directa contra GGML canónico con fixtures aleatorios y casos límite.
2. GEMV multibloque/multifila con conjuntos residentes en caché, con expulsión y de streaming.
3. Comparación en el mismo host contra Q4_K × Q8_K de llama.cpp fijado.
4. Integración mínima GGUF/operadores y paridad de logits.
5. Prefill/decode integral, tokens/s, TTFT, latencia total y RSS máximo.
