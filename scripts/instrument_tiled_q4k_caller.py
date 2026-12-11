#!/usr/bin/env python3
"""Instrument CPU MUL_MAT caller to report actual tensor types and tiled decisions."""
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
original = s

if "#include <stdio.h>" not in s:
    anchor = '#include "ggml-cpu-impl.h"'
    if anchor not in s:
        raise SystemExit("missing ggml-cpu-impl include anchor")
    s = s.replace(anchor, anchor + "\n#include <stdio.h>", 1)

anchor = "    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {"
replacement = r"""    const bool ronin_tiled_taken = ggml_compute_forward_mul_mat_tiled(params, dst);
    {
        static int ronin_mulmat_probe_count = 0;
        const int probe = __sync_fetch_and_add(&ronin_mulmat_probe_count, 1);
        if (probe < 128) {
            fprintf(stderr,
                "RONIN_MULMAT_CALL type=%d batch=%lld src0_extra=%d tiled_taken=%d ith=%d nth=%d\n",
                (int) src0->type, (long long) src1->ne[1], src0->extra != NULL,
                ronin_tiled_taken ? 1 : 0, params->ith, params->nth);
        }
    }
    if (ronin_tiled_taken) {"""
if anchor not in s:
    raise SystemExit("missing exact tiled caller anchor")
if "RONIN_MULMAT_CALL type=" not in s:
    s = s.replace(anchor, replacement, 1)

if s == original:
    raise SystemExit("caller instrumentation made no changes")
p.write_text(s)
print("caller_instrumentation=applied")
print("probe=first 128 MUL_MAT calls, all source tensor types")
