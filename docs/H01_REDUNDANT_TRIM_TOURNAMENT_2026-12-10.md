# H01 + redundant-work trimming tournament — 2026-12-10

**Workflow:** `.github/workflows/h01-redundant-trim-tournament.yml`  
**Run:** https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48547271814  
**Branch:** `experiment/q4k-prefetch-hypotheses`  
**Upstream control:** `ggml-org/llama.cpp@756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Model:** Qwen3.5-4B Q4_K_M, SHA256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`  
**Workload:** same ordered 50-prompt holdout, 192 max new tokens.  
**Fixed runtime for both baseline and candidate:** `--threads 4 --threads-batch 1` (H01).

## Experimental contract

Each of the ten independent jobs builds pristine pinned llama.cpp and one isolated candidate on the same GitHub-hosted runner. Both versions use the exact same H01 thread split, model file, prompts, context, warmup and generation settings. This isolates the code/build hypothesis from the thread configuration.

Every job records decode and prefill throughput, TTFT, wall time, RSS, completion, truncation and exact response parity. A candidate is not a winner unless all 50 prompts succeed and exact output parity holds; positive results require independent paired replication before merge.

## Ten hypotheses

| ID | Hypothesis | Candidate change |
|---|---|---|
| T01 | Remove redundant Q/K repeat materialization | Apply the previously parity-checked CPU GDN interleaved-broadcast patch |
| T02 | Whole-program visibility | GCC `-flto=auto` |
| T03 | Reduce indirect symbol dispatch | `-fno-semantic-interposition` |
| T04 | Reduce PLT indirection | `-fno-plt` |
| T05 | Remove frame-pointer bookkeeping | `-fomit-frame-pointer` |
| T06 | Reduce loop overhead where profitable | `-funroll-loops` |
| T07 | Combined LTO + symbol-dispatch reduction | `-flto=auto -fno-semantic-interposition` |
| T08 | Combined LTO + PLT reduction | `-flto=auto -fno-plt` |
| T09 | Combined LTO + frame-pointer omission | `-flto=auto -fomit-frame-pointer` |
| T10 | Combined LTO + loop unrolling | `-flto=auto -funroll-loops` |

**Interpretation:** T01 is a source-level removal of redundant graph materialization. T02–T10 are code-generation screening hypotheses that may eliminate overhead or expose compiler optimizations; they do not prove duplicate tensor computation has been removed. The next deeper source-level experiments remain (a) instrumenting repeated RHS activation packing across sibling projections, then safely reusing packed activations if confirmed, and (b) a multi-row Q4_K × Q8_K decode dot kernel with a one-row fallback and arithmetic-tail tests. Neither is claimed implemented in this tournament.

## Baseline for this series

H01 is selected as the fixed runtime configuration because it was the fastest thread split in the earlier screening set that retained exact output parity. Its prefill regression was substantial, however, so this series must report prefill and total wall time alongside decode; decode-only improvement is insufficient.

No candidate is approved for merge from one run. Compare only paired baseline/candidate measurements from the same runner, then repeat promising candidates independently.
