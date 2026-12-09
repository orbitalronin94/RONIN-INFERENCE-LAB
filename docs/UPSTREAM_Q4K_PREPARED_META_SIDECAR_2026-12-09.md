# Q4_K prepared metadata sidecar — integration hypothesis

**Date:** 2026-12-09  
**Upstream pin:** `ggml-org/llama.cpp@756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Target:** Qwen3.5-4B Q4_K_M  
**Status:** patch and manual A/B workflow prepared on `exp/upstream-prepared-q4k`; not yet compiled or benchmarked.

## Why this is the next experiment

The V7 prepared-scale full-row AVX2 kernel is the only Ronin Q4_K candidate that has repeatedly beaten the pinned upstream x86 kernel in interleaved kernel tests:

- First 3-runner tournament: 1.062×–1.102×, median 1.078×.
- Independent 3-runner repeat: 1.051×–1.083×, median 1.054×.
- A separate real Qwen3.5 Q4_K tensor test showed a smaller 1.046×–1.080× range against upstream, using synthetic Q8_K activations.

These are kernel/projection results only. They do not prove a full-model win. The VNNI row kernel is rejected: it measured roughly 2.5×–3.3× slower than upstream x86 on the available comparisons.

## Memory design change: metadata only

The measured V7 prototype uses a prepared block representation containing:

- fp16 `d` and `dmin`;
- 16 unpacked scale/min bytes;
- the original 128 Q4 payload bytes.

That prepared block is 148 bytes versus 144 bytes in canonical Q4_K. A separately allocated full prepared representation duplicates almost all of the original Q4 payload in memory. The earlier report's +2.78% figure compares the size of one representation with the canonical block size; it must not be interpreted as the total extra RSS when both original GGUF weights and a separate prepared copy are resident.

The new integration hypothesis stores **only the 16 scale/min bytes per Q4_K block**:

- Original 144-byte Q4_K blocks remain canonical and mmap-backed.
- The sidecar contains 16 bytes per block: 8 scales followed by 8 mins.
- The prepared dot reads `d`, `dmin` and `qs` directly from the original Q4_K block, and reads only unpacked scales/mins from the sidecar.
- Sidecar size is 16/144 = **11.11% of the Q4_K payload size**, rather than a second full copy.
- This metadata-only layout is a new hypothesis; it has not yet been measured. Its speed may differ from the full prepared-block result.

## Integration boundary

The patch deliberately keeps upstream's execution model:

1. Upstream retains GGUF loading, tokenizer, graph construction, scheduler, Q8_K activation quantization, sampling, server and fallback kernels.
2. The model loader prepares sidecars only for contiguous, 2D, host-resident Q4_K tensors in CPU-only mode (`n_gpu_layers=0`) and only when AVX2, FMA and F16C are available.
3. Sidecar tensors are allocated in an additional GGML context and CPU backend buffer owned by `llama_model::impl::ctxs_bufs`. Their lifetime therefore follows model lifetime; there is no process-global cache or unmanaged allocation.
4. The source tensor's CPU `extra` pointer references its sidecar tensor. The CPU matmul scheduler checks the existing Q4_K operation and its current one-row contract (`nrows=1`, `nrc=1`).
5. The prepared AVX2/FMA/F16C dot is called only when a valid sidecar is present. Every other shape/type/build falls through to the unmodified upstream dot implementation.

No GGUF bytes are rewritten, no quantization type is changed, and no global scheduler row count is altered.

## Patch and workflow

- Patch generator: [`scripts/patch_upstream_prepared_q4k.py`](../scripts/patch_upstream_prepared_q4k.py)
- Paired persistent-server A/B: [`.github/workflows/benchmark-upstream-prepared-q4k.yml`](../.github/workflows/benchmark-upstream-prepared-q4k.yml)
- Result summarizer: [`scripts/summarize_upstream_prepared_q4k.py`](../scripts/summarize_upstream_prepared_q4k.py)

The workflow builds pristine and patched llama.cpp from the same pinned upstream commit, then alternates three paired `llama-bench` runs and a persistent-server holdout. It records sidecar count/bytes/preparation time, server startup, p90 TTFT, p90 wall time, peak child RSS and output parity.

## Acceptance gate

The short gate requires all of the following:

- Median decode speedup at least 1.02× across three paired measurements.
- Median prefill ratio at least 0.98×.
- Exact generated-output parity for every holdout prompt.
- p90 TTFT no worse than 1.10× baseline.
- Server startup overhead no more than 2 seconds.
- Peak RSS increase no more than 512 MiB.
- Loader logs prove the prepared metadata sidecar was actually activated.

Passing the short gate is **not merge approval**. A candidate still needs the complete 50-prompt holdout and at least three independent runner executions. If full-model throughput does not improve after preparation, memory and cold-start costs, remove the patch and retain only the research result.

## Known risks

- The prepared dot changes floating-point accumulation order; exact output parity is mandatory.
- The `extra` field is backend-private. The experiment attaches it only to host-resident CPU tensors when no GPU layers are offloaded. Mixed-backend use is deliberately unsupported.
- The loader sidecar currently targets contiguous 2D Q4_K tensors. Views, transposed tensors and unsupported shapes retain upstream behavior.
- The metadata-only sidecar may be slower than the full prepared-block copy due to separate metadata and Q4 payload streams. The A/B workflow decides; no speedup is assumed.
- GCC/Clang x86 builds use a function-level AVX2/FMA/F16C target. Runtime CPU feature checks gate sidecar creation; other toolchains retain upstream behavior.
