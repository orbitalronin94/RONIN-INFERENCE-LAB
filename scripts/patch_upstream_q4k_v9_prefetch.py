#!/usr/bin/env python3
"""Patch only the pinned upstream AVX2 Q4_K dot loop with a prefetch experiment.

No V8 sidecar, model-loader change, cache allocation or alternate dispatch is
included: the candidate differs from pristine upstream only by four prefetch
hints per Q4_K block iteration.
"""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
path = root / "ggml/src/ggml-cpu/arch/x86/quants.c"
source = path.read_text()
needle = """   for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;"""
replacement = """   for (int i = 0; i < nb; ++i) {

        // H1: prefetch representative cache lines from the next Q4_K/Q8_K blocks.
        // This is the AVX2 Q4_K loop only; the tail guard avoids next-block hints.
        if (i + 1 < nb) {
            _mm_prefetch((const char *) x[i + 1].qs, _MM_HINT_T0);
            _mm_prefetch((const char *) (x[i + 1].qs + 64), _MM_HINT_T0);
            _mm_prefetch((const char *) y[i + 1].qs, _MM_HINT_T0);
            _mm_prefetch((const char *) (y[i + 1].qs + 128), _MM_HINT_T0);
        }

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;"""
if "H1: prefetch representative cache lines" not in source:
    if needle not in source:
        raise SystemExit("H1 marker missing in pinned upstream AVX2 Q4_K dot loop")
    path.write_text(source.replace(needle, replacement, 1))
print("V9 H1 upstream-only Q4_K prefetch patch applied")
