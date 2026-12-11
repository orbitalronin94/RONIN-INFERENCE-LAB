# Q4_K tiled-path isolation experiment

**Status:** pending rerun after correcting the pinned model checksum.  
**Upstream:** `ggml-org/llama.cpp@756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Model:** Qwen3.5-4B Q4_K_M, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.

## Question

Does the tiled K-quant `MUL_MAT` path help the complete Qwen3.5-4B workload on the hosted CPU runner, compared with the upstream fallback `vec_dot` path?

This is a path-isolation experiment, not a Ronin speedup claim. It changes no arithmetic and introduces no Ronin runtime kernel. It uses the upstream `GGML_CPU_TILED_MM` switch:

- `GGML_CPU_TILED_MM=1`: normal upstream dispatch; tiled matmul remains enabled where its type and batch gates accept it.
- `GGML_CPU_TILED_MM=0`: disable the tiled matmul path and let supported operations fall back to the ordinary CPU `vec_dot` route.

## Protocol

- Same pinned upstream commit, model bytes, runner, compiler flags, server binary, 4 decode threads / 1 batch thread, context 2048 and sampling settings.
- Three interleaved pairs by default; order alternates to reduce drift.
- Each condition runs the complete 50-prompt holdout, with three warmup prompts and a 32-token generation cap.
- Capture per-prompt TTFT, wall time, server-reported prefill/decode rates, peak child RSS, failures and exact output parity.
- Keep raw logs and per-condition JSON artifacts.

## Why this is the next gate

The Q4_K tiled driver converts F32 `src1` activations to Q8_K in its workspace when required, unpacks Q8_K rows into its tiled activation buffer, and repacks 16-row bands for the microkernel. The Q4_K tiled specialization uses `ACTBIAS=false`, but still has its own layout conversion/repack path. The source also has a narrow-batch path and a standard per-slab path.

Before changing these loops, measure whether the tiled route is actually beneficial for the target model and workload. If tiled-on loses, focus on the fallback path or the tiled profitability threshold. If tiled-on wins, the next candidate is a narrowly scoped optimization of activation unpack/repack and its workspace traffic—not an unproven global cache.

## Decision rule

Promote no change from this experiment. Use the paired results to choose the next source-level hypothesis. Any future patch must pass numeric correctness, sanitizer/fallback checks where applicable, and a repeated full-model A/B with no material RSS or quality regression.
