#!/usr/bin/env python3
"""Apply the V8 Q4_K scale-cache path, then add a conservative AVX2 software-prefetch experiment.

Hypothesis H1: prefetching the next Q4_K weight block and Q8_K activation block
while the current block is being accumulated may hide a portion of L1/L2 miss
latency. This is intentionally opt-in and keeps the upstream fallback intact.
"""
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
base = Path(__file__).with_name("patch_upstream_q4k_v8_scale_cache.py")
subprocess.run([sys.executable, str(base), str(root)], check=True)

path = root / "ggml/src/ggml-cpu/arch/x86/quants.c"
source = path.read_text()
needle = """    for (int i = 0; i < nb; ++i) {
        const uint8_t * sm = scale_cache + (size_t) i * 16;"""
replacement = """    for (int i = 0; i < nb; ++i) {
        // H1: issue next-block hints early; no out-of-range prefetch on the tail.
        if (i + 1 < nb) {
            _mm_prefetch((const char *) &x[i + 1], _MM_HINT_T0);
            _mm_prefetch((const char *) &y[i + 1], _MM_HINT_T0);
        }
        const uint8_t * sm = scale_cache + (size_t) i * 16;"""
if "H1: issue next-block hints early" not in source:
    if needle not in source:
        raise SystemExit("H1 insertion marker missing in V8 Q4_K kernel")
    path.write_text(source.replace(needle, replacement, 1))
print("V9 H1 software-prefetch experiment applied")
