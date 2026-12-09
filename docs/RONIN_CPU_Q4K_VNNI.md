# RoninCPU Q4_K × Q8_K AVX-512 VNNI prototype

**Status:** isolated microkernel prototype; not a GGUF loader or end-to-end model runtime.  
**Validation run:** GitHub Actions run 48294855558.  
**Runner:** Intel Xeon 6975P-C, 4 logical CPUs, 15,700 MB RAM, AVX-512F/BW/DQ/VNNI.  
**Compiler:** GCC, O3, scalar auto-vectorization disabled; AVX-512 VNNI function is target-attributed and guarded by runtime CPU feature detection.  
**Workload:** 32 cache-resident deterministic Q4_K/Q8_K block pairs, 200,000 dot products per repetition, three repetitions after warmup. Both paths use the same GGML Q4_K scale/min decoding and Q8_K activation-sum correction. Scalar and VNNI outputs passed parity for all 32 cases and produced identical aggregate checksums.

| Kernel | Median ns/block | p90 ns/block | Blocks/s |
|---|---:|---:|---:|
| Scalar reference | 127.578 | 128.072 | 7.84 million |
| AVX-512 VNNI | 18.9979 | 19.1121 | 52.64 million |

**Measured kernel ratio:** 6.72× median speedup over the scalar reference. This is a hot-cache dot-product result only; it does not establish a 6.72× model-inference speedup.

## Why this matters

Unlike the earlier Q4_0 prototype, this kernel operates on the Q4_K weight layout paired with Q8_K activations used by GGML's Q4_K vector-dot path. It is therefore a closer match to the Q4_K_M weights in the current model matrix. The kernel still needs integration into a minimal GGUF/operator path and comparison against llama.cpp's own AVX2 implementation.

## Next gates

1. Add randomized scale/quant fixtures and broader numeric tolerance tests.
2. Add cache-streaming and multiple-row GEMV tests; current working set is intentionally cache-resident.
3. Compare AVX-512 VNNI against the pinned llama.cpp Q4_K × Q8_K kernel on the same host.
4. Integrate into RoninCPU's minimal GGUF execution path and verify logits parity.
5. Only then compare end-to-end prefill, decode tokens/s, TTFT and peak RSS.
