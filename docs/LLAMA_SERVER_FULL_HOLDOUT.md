# Full-model persistent-server baseline

## Scope

This is a **llama.cpp baseline**, not a RoninCPU result. It measures a complete quantized model on one GitHub-hosted CPU runner, with the model loaded once and kept resident across a 50-prompt holdout.

Run: [GitHub Actions run #48309192609](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48309192609)  
Evidence: [downloadable run artifact](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48309192609/artifacts/16289397514)

## Frozen environment

| Field | Value |
|---|---|
| Model | `ggml-org/Qwen3.5-4B-GGUF`, revision `8d43d97` |
| Quantization | Q4_K_M |
| GGUF size | 3,032,091,584 bytes |
| GGUF SHA-256 | `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` |
| Engine | llama.cpp, commit `756aea708a097e27c1aa437c4f1a2059c592ab8a` |
| Compiler / CMake | GCC 15.2.0 / CMake 4.5.1 |
| Native build | `GGML_NATIVE=ON` |
| CPU | AMD EPYC 7763 64-Core Processor |
| Runner-visible CPU | 4 logical CPUs, 2 cores with SMT |
| Memory | 15 GiB RAM visible; 3 GiB swap |
| Threads | 4 |
| Context | 2,048 |
| Parallel slots | 1 |
| Sampling | temperature 0, seed 424242 |
| Output cap | 256 tokens per prompt |
| Reasoning | disabled; reasoning channel kept separate and not persisted |

The 64-core label is the host CPU model, **not** the amount of CPU allocated to this job. The runner exposed four logical CPUs.

## Results

<badge color="success">50/50 requests returned user-facing content</badge>

| Measurement | Result |
|---|---:|
| Holdout prompts | 50 |
| Successful / failed | 50 / 0 |
| Responses reaching the 256-token cap | 9 |
| Server startup | 3.017 s |
| Peak child RSS | 11,457.23 MiB |
| Median TTFT | 2.290 s |
| P90 TTFT | 2.908 s |
| Median request wall time | 18.927 s |
| P90 request wall time | 30.629 s |
| Median prefill throughput (server timings) | 18.901 tok/s |
| P90 prefill throughput | 20.045 tok/s |
| Median decode throughput (server timings) | 9.091 tok/s |
| P90 decode throughput | 9.530 tok/s |

### llama-bench cross-check

Three repetitions, four threads:

| Case | Throughput | Standard deviation |
|---|---:|---:|
| 512-token prompt / prefill | 21.973 tok/s | 0.232 |
| 128-token generation / decode | 9.397 tok/s | 0.091 |

The per-request server medians are lower than the isolated llama-bench numbers, as expected: they include the real chat template, request path and mixed prompt lengths.

## Interpretation and limits

- The persistent-server path is now valid: the model loaded once, stayed resident, and served all 50 prompts. No per-prompt model reload occurred.
- The previous empty-response failure was fixed by disabling template reasoning. The artifact records `reasoning_trace_stored=false`; only sanitized user-facing response text is retained.
- Nine responses ended at the configured 256-token cap. They are counted as successful generations but are length-truncated; increase the cap for a future quality-oriented evaluation.
- There is **no automated quality score** in this run. The 50 outputs need blind or human scoring against the holdout rubrics.
- These numbers describe llama.cpp on this runner. They do not yet demonstrate RoninCPU speedup or end-to-end superiority.

## Reproduction

The artifact contains the exact server command, CPU/toolchain capture, model and holdout hashes, per-prompt timings, sanitized responses, llama-bench JSON, and frozen manifest. Re-run the workflow with the same model revision, engine commit, thread count and CPU ISA to compare like with like.
