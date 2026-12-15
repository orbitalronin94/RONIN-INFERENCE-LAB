# MUL_MAT H21–H30 full-model tournament

This workflow is intentionally fail-closed. It creates ten isolated matrix jobs and allows all ten to run in parallel (`max-parallel: 10`). A preparation job builds the pristine upstream server once and uploads that frozen binary plus the pinned Qwen3.5-4B Q4_K_M GGUF. Each hypothesis then runs five interleaved A/B repetitions of the complete 50-prompt holdout on its own runner. Baseline and candidate use identical portable CPU build flags (`GGML_NATIVE=OFF`).

## Candidate patch contract

Each candidate must be implemented as a standalone patch against the pinned upstream commit:

- patches/mulmat/H21.patch — decode-only GEMV dispatch
- patches/mulmat/H22.patch — prefill multi-column kernel
- patches/mulmat/H23.patch — direct Q8_K consumer layout
- patches/mulmat/H24.patch — fused quantize-and-consume tile
- patches/mulmat/H25.patch — Q4_K weight-row packing
- patches/mulmat/H26.patch — integer-domain K accumulation
- patches/mulmat/H27.patch — Q8_K block-sum producer-consumer
- patches/mulmat/H28.patch — direct single-row accumulation
- patches/mulmat/H29.patch — parallel FFN gate/up fusion
- patches/mulmat/H30.patch — shape-aware MUL_MAT partition

The workflow rejects missing or non-applicable patches. No-op patches are not valid candidates. This branch does not claim that H21–H30 are implemented yet; the runner is the reproducible execution gate, not evidence of performance gains.

## Acceptance

- Fixed upstream commit: 756aea708a097e27c1aa437c4f1a2059c592ab8a
- Fixed model SHA-256: 217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14
- Fixed holdout: benchmarks/text-holdout-50.jsonl, exactly 50 prompts
- Five interleaved baseline/candidate pairs per hypothesis
- Exact response text and prompt-ID parity; 50/50 successful prompts for both builds
- Raw per-prompt responses, summaries, CPU topology, pins and source patch retained as artifacts
- Any missing patch, build failure, failed prompt or output mismatch rejects the candidate

The runner stores raw timing summaries. Performance promotion must additionally compare paired medians and p90/p50 latency, prefill/decode throughput, peak RSS and preparation cost; no candidate is promoted based only on a green workflow or microbenchmark.

## Why the workflow does not launch candidates yet

The H21–H30 document defines hypotheses, not implementations. The ten standalone patch files must be authored and reviewed before dispatch. The workflow deliberately refuses to substitute baseline-vs-baseline or no-op patches, which would produce misleading green results.
