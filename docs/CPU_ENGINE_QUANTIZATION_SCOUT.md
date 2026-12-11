# CPU engine and quantization scout

## Purpose

Screen whether an independent Rust inference engine or a different GGUF precision is worth a full-model paired test on Ronin's standard CPU runners.

## Runner class

The workflow uses `ubuntu-latest` and records the actual CPU, memory, ISA flags, disk and GPU visibility. The known free hosted class is CPU-only (about 4 vCPU / 16 GB RAM); the workflow does not assume a GPU exists.

## Engines

- **Control:** pinned upstream llama.cpp at `756aea708a097e27c1aa437c4f1a2059c592ab8a`.
- **CPU challenger:** RustingStrata `v1.8.2`, using its documented `--fast-cpu` path.
- **Not applicable to this runner:** Basalt's Blackwell GPU path and mehbul/strata's AMD ROCm GPU placement path. They need a separate GPU runner to be tested honestly.
- **Not the same project:** RustingStrata is distinct from mehbul/strata.

## Model and precision

Pinned model repository: `ggml-org/Qwen3.5-4B-GGUF`, revision `8d43d97`.

The workflow screens the available same-repository files:

- Q4_K_M
- Q8_0
- BF16

The 35B-A3B model from the post is not a valid workload for a 16-GB CPU runner: the documented Q5_K_M pack is about 39.5 GB. The post's 4Bits XL pack is not one of the pinned GGUF files and is excluded rather than silently converted or compared as if identical.

## Method and interpretation

Each engine is measured with 4 threads, a 512-token prompt, 64 generated tokens and 3 repetitions, on the same hosted runner. The built-in benchmark implementations do not necessarily use identical prompt contents or timing boundaries. This is a **screening workflow**, not a final head-to-head claim.

Any promising result must be followed by an identical-prompt, paired full-model benchmark and output/quality validation before integration or performance claims. No merge is performed by this workflow.


## Launch

Manually requested by the project owner; the branch push trigger is used to start the diagnostic workflow.
