# RoninCPU Q4_K × Q8_K AVX-512 VNNI prototype

**Status:** isolated microkernel prototype; not a GGUF loader or end-to-end model runtime.  
**Primary comparison run:** GitHub Actions run 48295252572. AVX2 parity was additionally verified in run 48295282230.  
**Runner:** Intel Xeon 6975P-C, 4 logical CPUs, 15,700 MB RAM, AVX-512F/BW/DQ/VNNI.  
**Compiler:** GCC, O3, scalar auto-vectorization disabled; AVX-512 VNNI function is target-attributed and guarded by runtime CPU feature detection.  
**Workload:** 32 cache-resident deterministic Q4_K/Q8_K block pairs, 200,000 dot products per repetition, three repetitions after warmup. All paths use the same GGML Q4_K scale/min decoding and Q8_K activation-sum correction. VNNI passed per-case parity on the Intel run; AVX2 passed per-case parity on a separate AMD runner. All reported aggregate checksums matched the scalar reference.

| Kernel | Median ns/block | p90 ns/block | Blocks/s |
|---|---:|---:|---:|
| Scalar reference | 127.871 | 129.041 | 7.82 million |
| AVX2 | 19.3104 | 19.5848 | 51.79 million |
| AVX-512 VNNI | 18.5590 | 18.5890 | 53.88 million |

**Measured kernel ratios:** 6.89× over the scalar reference, but only 1.04× over AVX2 on this host. The VNNI advantage over AVX2 is small and should not be called a meaningful win yet. This is a hot-cache dot-product result only; it does not establish a 6.89× model-inference speedup.

## Why this matters

Unlike the earlier Q4_0 prototype, this kernel operates on the Q4_K weight layout paired with Q8_K activations used by GGML's Q4_K vector-dot path. It is therefore a closer match to the Q4_K_M weights in the current model matrix. The kernel still needs integration into a minimal GGUF/operator path and comparison against llama.cpp's own AVX2 implementation. The current AVX2 microkernel is a standalone implementation of the same Q4_K × Q8_K arithmetic; its measured throughput is already close to VNNI, so the next optimization should target scale/min unpack overhead, fused multi-block execution and streaming memory rather than merely widening SIMD.

## Next gates

1. Add randomized scale/quant fixtures and broader numeric tolerance tests.
2. Add cache-streaming and multiple-row GEMV tests; current working set is intentionally cache-resident.
3. Compare AVX-512 VNNI against the pinned llama.cpp Q4_K × Q8_K kernel on the same host.
4. Integrate into RoninCPU's minimal GGUF execution path and verify logits parity.
5. Only then compare end-to-end prefill, decode tokens/s, TTFT and peak RSS.
