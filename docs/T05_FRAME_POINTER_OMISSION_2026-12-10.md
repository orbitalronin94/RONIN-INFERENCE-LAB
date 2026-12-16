# T05 — Omit frame pointers (2026-12-10)

## Decision

`-fomit-frame-pointer` is retained in the current Release build profile so baseline and candidate builds use a consistent toolchain configuration. It is **not a confirmed performance win**: the first paired run was positive, but the independent three-pair repeat was mixed. Do not attribute a general speedup to T05.

This is a compiler/build configuration change. It does not modify llama.cpp runtime source or alter model math.

## Paired full-model evidence

- GitHub Actions run: [48547271814](https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48547271814)
- Job: T05 — Omit frame pointers.
- Upstream commit: `756aea708a097e27c1aa437c4f1a2059c592ab8a`.
- Model: `ggml-org/Qwen3.5-4B-GGUF`, revision `8d43d97`.
- Model file: `Qwen3.5-4B-Q4_K_M.gguf`.
- Model SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.
- Candidate flags: `-O3 -DNDEBUG -fomit-frame-pointer`.
- Threads: 4 decode / 1 batch; `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`.
- Holdout: 50 prompts, up to 192 generated tokens; persistent model process.

| Metric | Pristine upstream | T05 candidate | Change |
|---|---:|---:|---:|
| Median decode | 7.058 tok/s | 7.608 tok/s | **+7.79%** |
| Median prefill | 23.777 tok/s | 24.408 tok/s | **+2.65%** |
| Median TTFT | 1.890 s | 1.801 s | −4.71% |
| Median wall per prompt | 20.665 s | 19.377 s | **−6.23%** |
| p90 wall per prompt | 28.885 s | 27.203 s | −5.82% |
| Peak child RSS | 12944.22 MiB | 12944.05 MiB | −0.17 MiB |

Correctness and completion:
- Exact output parity: **true**.
- Successful prompts: **50/50** on both variants.
- Failed prompts: **0** on both variants.
- Length-truncated prompts: 15 on both variants.
- Model bytes, upstream SHA, prompt set, generation cap and thread configuration were held constant within the pair.

## Interpretation and limits

The result is encouraging because decode, prefill, TTFT and wall time all moved in the same favorable direction while exact generated text remained identical. It is not yet a repeatability claim: this is one paired run on one GitHub-hosted runner. Hosted CPU scheduling and frequency variation can affect the size of the observed gain.

Next acceptance check: run at least three additional independent paired baseline/candidate executions, preserve raw artifacts, and report each pair separately. Do not combine T05 with LTO, PLT or loop-unrolling flags until those combinations pass their own paired full-model gate.

## Build-profile application

The Release build commands in `.github/workflows/benchmark-upstream-q4k-vnni.yml` now pass the flag to both pristine upstream and candidate builds. This keeps future A/B comparisons on the same default build profile; a pristine comparison for T05 itself must explicitly build its control without the flag.


## Follow-up status — 2026-12-16

The later three-pair repeat remains the deciding evidence: geometric-mean decode change −0.28%, with paired wall deltas −1.65%, −0.75% and +5.20%. The H28 + T05 combined full-model experiment added another check; its first three-pair run was effectively neutral (decode +0.20%, prefill −0.81%, TTFT −0.73%, wall +0.12%) despite exact output parity. A second clean combined run is still in progress and has no artifact available yet. Until that run completes with inspectable raw results, T05 remains an unconfirmed build-profile hypothesis, not a mergeable speed optimization on its own.
