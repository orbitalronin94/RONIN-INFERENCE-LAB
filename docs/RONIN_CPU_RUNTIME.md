# RoninCPU — CPU inference runtime research and implementation plan

**Status:** experimental kernel lab, not yet a production inference runtime.  
**Target:** GitHub-hosted 4-vCPU / 16-GB CPU runner and commodity x86-64 first; ARM64 later.  
**Baseline:** pinned llama.cpp, same GGUF, prompt, context, thread count and CPU.

## Research basis (2026)

1. **T-SAR (DATE 2026)** — ternary CPU inference with SIMD-register-resident lookup generation rather than memory LUT traffic. Its reported gains apply to ternary weights and its own execution path; they are not transferable to Qwen Q4_K_M. [Paper](https://doi.org/10.23919/DATE69613.2026.11539096).
2. **FairyFuse (Apr 2026)** — fuses the eight real-valued sub-GEMVs of a widely-linear ternary layer into AVX-512 masked add/sub loops, avoiding floating-point multiplication. The paper reports 29.6x kernel speedup and 32.4 tok/s on one Xeon 8558P; this is a ternary-model result, not a claim about dense GGUF models. [arXiv:2604.20913](https://arxiv.org/abs/2604.20913).
3. **I/O for LLM Inference survey (Jul 2026)** — frames decode as a weight/KV/activation data-movement problem and recommends roofline-guided optimization rather than assuming compute is the bottleneck. [Survey](https://link.springer.com/article/10.1007/s10462-026-11651-1).
4. **SpecGen / PillarAttn (2026)** — self-speculative decoding with sparse attention, unified draft/verify scheduling and dynamic KV management; reported up to 2.13x throughput in its evaluated workloads. Treat as a later research lane because sparse attention and draft verification can regress small-batch CPU latency. [MIT 2026 report](https://www.mtl.mit.edu/sites/default/files/media/documents/2026/2026AnnualReport_final.pdf#page=24).

## Design principles

- Optimize bytes moved per generated token first. At batch=1, decode is generally weight-bandwidth-bound; measure the actual runner's memory bandwidth and cache hierarchy.
- Fuse dequantization with GEMV so intermediate FP16/FP32 weight tensors are not materialized.
- Provide runtime-dispatched kernels: scalar reference, AVX2, AVX-512 (when supported), and later NEON. Never compile the whole binary for a feature the runner may not have.
- Keep a strict scalar reference path and numerical parity tests for every SIMD kernel.
- Separate model-family kernels from general GGUF support. Ternary kernels require ternary-trained/converted weights; they cannot accelerate Qwen3.5 Q4_K_M without changing its representation and validating quality.
- Treat speculative decoding, KV quantization and prefix reuse as independent experiments with measured break-even points.

## Implementation stages

### R0 — kernel lab
- Q4_0 block fused-dequant dot-product microkernel with scalar reference, AVX2 and runtime-dispatched AVX-512 path; plus an isolated Q4_K × Q8_K AVX-512 VNNI dot-product prototype.
- Correctness tests over deterministic and randomized blocks, with CPU feature detection before AVX-512 execution.
- Microbenchmark reports ns/block and effective values/s for scalar, AVX2 and AVX-512; this is kernel-only, not tokens/s.
- Q4_K × Q8_K AVX2 and VNNI prototypes now pass parity. On an Intel Xeon 6975P-C, VNNI measured 6.89× over scalar but only 1.04× over AVX2, so the wider SIMD path is not yet a meaningful win. See [Q4_K VNNI report](RONIN_CPU_Q4K_VNNI.md). It remains a hot-cache microkernel, not an end-to-end result.

### R1 — GGUF reader and operator graph
- Minimal safe GGUF metadata/tensor reader; reject unsupported tensor types explicitly.
- Map supported tensor layouts to an operator graph; do not silently fall back to a different quantization.
- Model-specific correctness tests against llama.cpp logits on a tiny fixed fixture.

### R2 — end-to-end single-token decode
- Embedding, RMSNorm, RoPE, attention, KV cache, SwiGLU/MLP and output projection.
- Compare logits and generated tokens against llama.cpp within declared tolerances.
- Benchmark prefill and decode separately at context 128/512/2048/4096.

### R3 — scheduling and memory
- Thread pinning/affinity experiments, NUMA awareness where available, cache-line-aligned weights, prefetch distance sweeps.
- KV cache F16/Q8/Q4 experiments; report quality delta and memory footprint.
- Batch=1 latency remains the primary UX metric; throughput batching is a separate lane.

### R4 — research extensions
- Ternary execution path inspired by T-SAR/FairyFuse only for compatible ternary weights.
- Self-speculative decoding / sparse attention only after a CPU draft/verify cost model shows a break-even.
- Compare every change against pinned llama.cpp and the previous RoninCPU commit, with 3 repeats and median/p90.

## Promotion gates

No claim that RoninCPU is faster until end-to-end decode tokens/s and TTFT improve on the same runner, same model file/hash, same prompt/context/threads, with no quality regression beyond the declared tolerance. Kernel microbenchmarks alone do not satisfy this gate. Every run stores CPU flags, compiler, flags, engine commit, model SHA-256, peak RSS, median and p90.

## First implementation

The controlled three-repeat hosted-runner measurement is recorded in [RONIN_CPU_KERNEL_BASELINE.md](RONIN_CPU_KERNEL_BASELINE.md): AVX2 reached 5.61 ns/block vs 14.19 ns/block scalar (2.53× median kernel speedup, matching checksums). A runtime-dispatched AVX-512 variant has been measured. A second, Q4_K × Q8_K prototype now has scalar, AVX2 and AVX-512 VNNI paths. VNNI is only 4% faster than AVX2 in the first same-host comparison, so the next work is reducing scale decode and improving multi-block/memory behavior, not claiming a large SIMD gain. This remains a hot-cache synthetic Q4_0 microbenchmark, not an end-to-end inference speedup.

`runtime/ronin_cpu/q4_0_gemv.cpp` is an isolated kernel experiment. It is not yet a GGUF loader, transformer runtime, or a replacement for llama.cpp.
