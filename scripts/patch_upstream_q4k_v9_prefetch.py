#!/usr/bin/env python3
"""Patch only the pinned upstream AVX2 Q4_K dot loop with a prefetch experiment.

No V8 sidecar, model-loader change, cache allocation or alternate dispatch is
included: the candidate differs from pristine upstream only by two prefetch
hints per Q4_K block iteration.
"""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
path = root / "ggml/src/ggml-cpu/arch/x86/quants.c"
source = path.read_text()
needle = """   for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);"""
replacement = """   for (int i = 0; i < nb; ++i) {

        // H1: prefetch the next packed weight and activation blocks.
        // The guard avoids forming a one-past-end block address on the tail.
        if (i + 1 < nb) {
            _mm_prefetch((const char *) x[i + 1].qs, _MM_HINT_T0);
            _mm_prefetch((const char *) (x[i + 1].qs + 64), _MM_HINT_T0);
            _mm_prefetch((const char *) y[i + 1].qs, _MM_HINT_T0);
            _mm_prefetch((const char *) (y[i + 1].qs + 128), _MM_HINT_T0);
        }

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);"""
if "H1: prefetch the next packed weight" not in source:
    if needle not in source:
        raise SystemExit("H1 marker missing in upstream AVX2 Q4_K dot loop")
    path.write_text(source.replace(needle, replacement, 1))
print("V9 H1 upstream-only Q4_K prefetch patch applied")
