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
