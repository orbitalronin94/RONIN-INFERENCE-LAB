# RoninCPU — Q4_0 kernel baseline / Referencia inicial del kernel Q4_0

[English](#english) · [Castellano](#castellano)

## English

### AMD EPYC 7763 — AVX2

**Run:** [GitHub Actions 48289174082](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48289174082)  
**Runner:** AMD EPYC 7763, 4 logical CPUs, AVX2 + FMA, 15,983 MB RAM.  
**Workload:** 500,000 repetitions of one synthetic 32-value Q4_0 block dot product. Scalar and AVX2 paths produced the same checksum.

| Kernel | Median ns/block | Blocks/s |
|---|---:|---:|
| Scalar reference | 14.1912 | 70.47 million |
| AVX2 | 5.61121 | 178.22 million |

The scalar reference was compiled with auto-vectorization disabled using -fno-tree-vectorize. Both paths ran three measured repetitions after one warmup. AVX2 measured **2.53×** faster than the scalar reference (p90: 14.3414 vs 5.6118 ns/block).

This is an isolated synthetic Q4_0 kernel measurement. It does not include GGUF loading, transformer operators, full-layer memory traffic, KV cache, scheduling or tokenization. It is not a model-inference speedup.

### Intel Xeon Platinum 8573C — AVX-512 dispatch

**Run:** [GitHub Actions 48293782726](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48293782726)  
**Runner:** Intel Xeon Platinum 8573C, 4 logical CPUs, 15,982 MB RAM; AVX-512F/BW, FMA and AVX-512 VNNI available.  
**Workload:** 500,000 repetitions of one synthetic 32-value Q4_0 block dot product, three measured repetitions after warmup. All paths produced the same checksum.

| Kernel | Median ns/block | p90 ns/block | Blocks/s | Speedup |
|---|---:|---:|---:|---:|
| Scalar reference | 18.6859 | 18.7773 | 53.52 million | 1.00× |
| AVX2 | 9.11111 | 9.16810 | 109.76 million | 2.05× |
| AVX-512 | 4.35805 | 4.50885 | 229.46 million | 4.29× |

On this host AVX-512 is 2.09× faster than this AVX2 path for the isolated kernel. This is not a cross-run comparison with the AMD result above: the CPU and runner differ. The implementation uses AVX-512F/BW and FMA; it does not yet use VNNI for this Q4_0 path.

### Interpretation

These measurements established the first SIMD baseline for RoninCPU. They motivated the later Q4_K × Q8_K prototype, which is more relevant to common Q4_K_M model weights. All figures remain microkernel-only and must not be extrapolated to tokens/s.

---

## Castellano

### AMD EPYC 7763 — AVX2

**Ejecución:** [GitHub Actions 48289174082](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48289174082)  
**Runner:** AMD EPYC 7763, 4 CPU lógicas, AVX2 + FMA, 15.983 MB de RAM.  
**Carga:** 500.000 repeticiones de un producto escalar sintético por bloque Q4_0 de 32 valores. Las rutas escalar y AVX2 produjeron el mismo checksum.

| Kernel | Mediana ns/bloque | Bloques/s |
|---|---:|---:|
| Referencia escalar | 14,1912 | 70,47 millones |
| AVX2 | 5,61121 | 178,22 millones |

La referencia escalar se compiló con la autovectorización desactivada mediante -fno-tree-vectorize. Ambas rutas ejecutaron tres repeticiones medidas tras un calentamiento. AVX2 fue **2,53×** más rápido que la referencia escalar (p90: 14,3414 frente a 5,6118 ns/bloque).

Es una medición aislada de un kernel Q4_0 sintético. No incluye carga GGUF, operadores Transformer, tráfico de memoria de capas completas, KV cache, planificación ni tokenización. No es una mejora de velocidad de inferencia de modelos.

### Intel Xeon Platinum 8573C — dispatch AVX-512

**Ejecución:** [GitHub Actions 48293782726](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48293782726)  
**Runner:** Intel Xeon Platinum 8573C, 4 CPU lógicas, 15.982 MB de RAM; AVX-512F/BW, FMA y AVX-512 VNNI disponibles.  
**Carga:** 500.000 repeticiones de un producto escalar sintético por bloque Q4_0 de 32 valores, tres repeticiones medidas tras calentamiento. Todas las rutas produjeron el mismo checksum.

| Kernel | Mediana ns/bloque | p90 ns/bloque | Bloques/s | Mejora |
|---|---:|---:|---:|---:|
| Referencia escalar | 18,6859 | 18,7773 | 53,52 millones | 1,00× |
| AVX2 | 9,11111 | 9,16810 | 109,76 millones | 2,05× |
| AVX-512 | 4,35805 | 4,50885 | 229,46 millones | 4,29× |

En este host, AVX-512 es 2,09× más rápido que esta ruta AVX2 para el kernel aislado. No es una comparación entre ejecuciones equivalentes con el resultado AMD anterior: cambian CPU y runner. La implementación utiliza AVX-512F/BW y FMA; todavía no utiliza VNNI en esta ruta Q4_0.

### Interpretación

Estas mediciones establecieron la primera referencia SIMD de RoninCPU. Motivaron el prototipo posterior Q4_K × Q8_K, más relevante para los pesos habituales de modelos Q4_K_M. Todas las cifras siguen siendo exclusivas de microkernels y no deben extrapolarse a tokens/s.
