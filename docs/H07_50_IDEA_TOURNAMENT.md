# H07 50-idea optimization tournament

Baseline source: `11c6d70b56bc5d0ef596d5916eace724368659e825b4cdaed2faf5df26a6e2a9`.
Baseline build profile: release + `-C target-cpu=native` (H07).
Pinned model: Qwen3.5-4B Q4_K_M, SHA256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.
Pinned llama.cpp: `756aea708a097e27c1aa437c4f1a2059c592ab8a`.

## Measurement contract

- Candidate and llama.cpp run on the same GitHub-hosted runner, pinned to CPU 0-3, four threads.
- Five alternating paired repetitions per candidate.
- Same GGUF, prompt/token ID, compiler release profile and model loading excluded from timed region.
- Require greedy next-token parity on every repetition.
- Record median tok/s, p90 latency, runner CPU identity, worker count and threshold.
- Current native harness is a full-model **single-token forward** measurement, not autoregressive generation with KV cache. No claim of end-to-end decode victory is permitted from this harness.
- A candidate is provisional until it is repeated against both H07 and llama.cpp on the same runner. Promotion requires stable repeated evidence and a clean Rust test suite.

## Tournament stages

### Stage 0 — runtime configuration (currently running)

This stage uses existing runtime controls only; no kernel code is changed:
- H07 default (2 Q4_K workers, 1024-row threshold).
- 1, 2, 3 and 4 workers.
- 4 workers with 128, 256, 512 and 2048 row thresholds.
- Combined 3 workers + 256 threshold; 4 workers + 512 threshold.

Workflow: `.github/workflows/h07-50-idea-tournament.yml`.

### Stage 1 — isolated code hypotheses

Each implementation must be isolated behind its own candidate commit/branch, tested against H07 and llama.cpp before combining:
1. Worker pool / scheduling: ideas 3-9.
2. Q4_K/VNNI kernel: ideas 11-22.
3. Activation and memory reuse: ideas 23-30.
4. Transformer elementwise operations: ideas 31-38.
5. Gated DeltaNet and attention: ideas 39-46.
6. Output projection / measurement: ideas 47-50.

Ideas 1-2 and 10 are covered in Stage 0 or a focused follow-up matrix. Each code hypothesis must include numerical tests against the reference path.

### Stage 2 — combination tournament

Do not combine every permutation blindly. Use a staged, interaction-aware tournament:
- Pairwise combinations among the top two individually winning candidates from each subsystem.
- Cross-subsystem pairs: best CPU scheduler × best Q4_K kernel; best Q4_K × activation reuse; best elementwise × GDN; best LM-head path × best GEMV.
- Three-way combinations from the top two pairwise results, keeping at most one candidate per subsystem.
- Greedy promotion ladder: add one subsystem winner at a time to the current best and remeasure against H07 + llama.cpp.
- Ablation: remove each component from the best combined candidate to prove its marginal contribution.
- Final confirmation: five or more fresh paired repetitions, then a second independent workflow run.

No interaction result is accepted without the exact source SHA and per-candidate artifacts.

## Hypothesis register (50 ideas)

### CPU execution
1. Sweep Q4_K worker count 1-4.
2. Tune `RONIN_Q4K_MIN_ROWS` by matrix size.
3. Persistent worker pool.
4. Shared GEMV scheduler.
5. Work partition by block count rather than rows alone.
6. Avoid worker startup for small matrices.
7. Dynamic load balancing across row chunks.
8. Parallelize independent layer work without oversubscription.
9. CPU topology / affinity-aware scheduling.
10. Specialized LM-head parallel scheduling.

### Q4_K and matrix-vector kernels
11. Q4_K × Q8_K VNNI with independent accumulators.
12. Multi-block unrolling.
13. Fuse nibble unpack and SIMD accumulation.
14. Safe 32-bit accumulation where bounds prove no overflow.
15. Reuse scales and minima.
16. Adaptive prefetch.
17. Compare AVX2 and AVX-512 accumulator layouts.
18. Small/medium matrix specialized kernels.
19. Large LM-head specialized kernel.
20. Reduce FP16 scale conversion and reloads.
21. Fuse activation quantization with block processing.
22. Multi-block VNNI kernel.

### Activation and memory reuse
23. Quantize one activation once for multiple projections.
24. Share Q/K/V activation quantization.
25. Share FFN gate/up activation quantization.
26. Reuse layer output buffers.
27. Per-layer memory arena.
28. Persistent GEMV scratch buffers.
29. Cache tensor metadata / pre-resolve tensor handles.
30. Direct access to mmap-backed weights without copies.

### Transformer operations
31. SIMD RMSNorm.
32. In-place RMSNorm.
33. Fuse RMSNorm and SiLU gating where numerically valid.
34. SIMD and in-place SwiGLU.
35. SIMD residual add.
36. SIMD sigmoid, SiLU and softplus.
37. Fuse adjacent elementwise operations.
38. Specialize operators for validated Qwen3.5 dimensions.

### Gated DeltaNet / attention
39. SIMD recurrent-state dot products.
40. Fuse decay, delta and state update.
41. Fuse state update and output read.
42. SIMD causal SSM convolution.
43. Fuse convolution and SiLU.
44. Remove temporary Q/K/V/gate allocations.
45. Vectorize GDN normalization by head.
46. Optimize GQA and remove redundant attention work.

### Output / architecture / measurement
47. Integrate greedy argmax into LM-head projection.
48. Precomputed per-layer execution plan.
49. Per-layer/per-op timing and cycle profiler.
50. Hardware-counter analysis for instructions, cache and bandwidth.

## Promotion rule

No automatic merge. The winning candidate must beat H07 and improve its paired ratio to llama.cpp, preserve token parity, pass tests, and survive repeat confirmation. If the best candidate remains below llama.cpp, report the exact deficit; never label it a victory.
