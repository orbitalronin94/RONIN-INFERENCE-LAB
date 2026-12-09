# Frozen benchmark preparation / Preparación congelada de benchmarks

## Purpose

Avoid paying the same setup cost on every benchmark iteration while keeping every result reproducible. A benchmark run consumes a frozen set of source, toolchain, runtime binary, model files and holdout data. Preparation and measurement are separate phases.

## Reuse layers

1. **Pinned engine sources and build caches.** The fast paired bake-off pins both `llama.cpp` and `ik_llama.cpp`. Each has a separate cache path and key containing runner OS, exact upstream commit, native build profile, compiler version, CMake version, sanitized CPU model and a SHA-256 fingerprint of CPU instruction flags. A cache miss fetches only the pinned commit (shallow fetch), then CMake builds `llama-server` and `llama-bench`. A cache hit still runs CMake configure/build and CLI preflight, so an incomplete or incompatible cache cannot silently pass.
2. **Per-run frozen model pool.** Each GGUF is downloaded once, SHA-256 verified and retained in `models/` for the whole workflow run, so later stages never redownload it. A 3 GB Qwen GGUF cross-run Actions cache was tested, but restoring it remained in progress for more than 3 minutes, while direct Hugging Face downloads took 6–43 seconds across the measured runners; cross-run weight caching is therefore disabled. The full matrix also stays out of the 10 GB Actions cache limit.
3. **Pinned holdout and configuration.** The holdout and model matrix come from the exact source revision downloaded at the start of the run. Their hashes/revisions are captured in the manifest.
4. **Immutable run manifest.** `scripts/write_frozen_manifest.py` records source and engine revisions, toolchain, runner, thread count, holdout hash, binary hash, and every downloaded GGUF's size and SHA-256. The manifest is uploaded with the raw benchmark evidence.

## Cache invalidation

The build cache key changes when any of these change: runner OS, llama.cpp commit, native build profile, C++ compiler version, CMake version, CPU model or CPU instruction-set fingerprint. This is mandatory while `GGML_NATIVE=ON`: never reuse a native binary across Intel/AMD or different feature sets. Change the key inputs whenever build flags or required targets change. Do not restore a cache from a different upstream commit. The build is reconfigured and preflighted after every restore. There is deliberately no cross-ISA restore fallback.

## Fast paired-engine iteration\n\n`.github/workflows/benchmark-two-engines-one-model.yml` is the default iteration loop: one frozen Qwen3.5-4B Q4_K_M GGUF, the same 50-question holdout source, one runner, and the same thread/context/token settings for `llama.cpp` and `ik_llama.cpp`. The default quick pass scores 8 prompts with a 128-token cap and runs `llama-bench` at pp256/tg64 with two repetitions. Dispatch inputs expand the holdout to 16 or 50 prompts and the generation cap to 64/128/256 tokens. The model is downloaded and SHA-256 checked once, then both engines consume that exact file. Engine order alternates by workflow run number to reduce fixed-order page-cache bias. The paired artifact includes per-engine manifests and a comparison JSON; it reports speed and completion success, not an automatic quality score.\n\nThe full four-model tournament and the one-engine full holdout remain manual workflows; they are no longer launched on every push.\n\n## Build target profiles

The persistent-server tournament caches the pinned `llama-server` + `llama-bench` build. The legacy CLI smoke workflow uses a separate `full-tools-v1` cache profile containing `llama-cli`, `llama-server` and `llama-bench`; on its first run it may restore the same-commit server build as a fallback, compile the additional CLI target, then save the complete profile. Keep target profiles distinct unless every workflow builds and validates the same tool set. This prevents a cache hit from silently restoring a build tree that lacks the executable a workflow needs.

## Large model weights and GitHub limits

Do not put the entire model matrix into `actions/cache` by default. GitHub Actions caches are size-limited, can be evicted, and can be costly to save/restore for multi-GB GGUFs. Model weights are instead frozen once within the run and verified by SHA-256. If cross-run model persistence becomes necessary, use a separately managed content-addressed object store or release asset with explicit retention and checksum verification; a cache hit must never be required for correctness.

## Correctness boundaries

- Never reuse a compiled binary across a changed source revision, compiler, CMake version, or build configuration.
- Never reuse a model by filename alone; verify its SHA-256 against the frozen manifest.
- Never rerun expensive correctness checks only because the benchmark repetition count changed. Rerun them when the kernel, fixtures, compiler flags affecting arithmetic, or reference implementation changes.
- Keep a fast compile/smoke check on every relevant change.
- Separate setup time from measured kernel/model time. Report both when evaluating workflow efficiency.
- Preserve failed, partial and OOM runs; the manifest is written with `if: always()` so partial preparation remains diagnosable.

## Pipeline

```text
PIN SOURCE + TOOLCHAIN
        |
RESTORE EXACT BUILD CACHE ---- cache miss ---> SHALLOW FETCH + BUILD
        |                                      |
        +---------------- PREFLIGHT <----------+
                         |
              FREEZE MODEL FILES
                 + SHA-256
                         |
                WRITE MANIFEST
                         |
             PARALLEL / SERIAL TESTS
                         |
             RAW RESULTS + MANIFEST
```

## Current scope

The paired iteration workflow freezes both pinned engine builds across workflow runs and retains its single downloaded GGUF throughout the paired run. It does not claim that model weights persist across separate GitHub Actions runs. The 6-hour runner limit remains a hard ceiling; split long experiments into separate jobs that consume the same frozen manifest/artifacts where practical.
