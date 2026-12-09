# RoninCPU Q4_0 kernel prototype — first CPU measurement

**Run:** GitHub Actions validation run 48289174082  
**Runner:** AMD EPYC 7763, 4 logical CPUs, AVX2 + FMA, 15,983 MB RAM  
**Compiler:** runner C++ compiler, `-O3 -std=c++17 -mavx2 -mfma`  
**Workload:** 500,000 repetitions of one synthetic 32-value Q4_0 block dot product. Scalar and AVX2 paths produced the same checksum.

| Kernel | ns/block | blocks/s |
|---|---:|---:|
| Scalar reference | 14.1912 | 70.47 million |
| AVX2 | 5.61121 | 178.22 million |

**Controlled remeasurement:** compiler auto-vectorization was disabled for the scalar reference with `-fno-tree-vectorize`; both paths ran 3 repetitions after one warmup.

**Measured kernel ratio:** 2.53× median speedup for AVX2 over the scalar reference (p90: 14.3414 vs 5.6118 ns/block). Both paths produced the same checksum. It does **not** establish a 3.45× model-inference speedup: the benchmark isolates one synthetic Q4_0 block and does not include GGUF unpacking, transformer operators, memory traffic across full layers, KV cache, scheduling or tokenization.

Next gates:
1. Add Q4_K block support and compare against a scalar reference.
2. Run cache-resident and memory-streaming kernel tests with multiple block counts.
3. Integrate the operator into a minimal GGUF execution path.
4. Compare end-to-end decode tokens/s and TTFT against pinned llama.cpp on the same model/hash and runner.


## AVX-512 runtime-dispatch measurement — 2026-12-09

**Run:** GitHub Actions validation run 48293782726  
**Runner:** Intel Xeon Platinum 8573C, 4 logical CPUs, 15,982 MB RAM; AVX-512F/BW, FMA and AVX-512 VNNI exposed.  
**Compiler:** GCC on the hosted runner, O3, scalar auto-vectorization disabled; AVX-512 is compiled as a function-targeted variant and selected only after runtime CPU feature checks.  
**Workload:** 500,000 repetitions of one synthetic 32-value Q4_0 block dot product, three repetitions after warmup. Scalar, AVX2 and AVX-512 paths produced the same checksum.

| Kernel | Median ns/block | p90 ns/block | Blocks/s | Speedup vs scalar |
|---|---:|---:|---:|---:|
| Scalar reference | 18.6859 | 18.7773 | 53.52 million | 1.00× |
| AVX2 | 9.11111 | 9.16810 | 109.76 million | 2.05× |
| AVX-512 | 4.35805 | 4.50885 | 229.46 million | 4.29× |

On this host, AVX-512 is 2.09× faster than the AVX2 implementation for this isolated kernel. This is not a cross-run comparison with the earlier AMD EPYC 7763 result; CPU and runner differed. The implementation uses AVX-512F/BW and FMA, not the available VNNI instructions yet.

Next: implement a Q4_K block path that matches the actual Q4_K_M model format, then test AVX-512 VNNI activation quantization and streaming-memory workloads. Do not extrapolate these hot-cache Q4_0 figures to tokens/s.
