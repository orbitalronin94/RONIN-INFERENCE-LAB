#!/usr/bin/env python3
"""Instrument CPU MUL_MAT and MUL_MAT_ID callers by source tensor type."""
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
        static int ronin_type_counts[32] = {};
        const int ronin_type = (int) src0->type;
        if (ronin_type >= 0 && ronin_type < 32) {
            const int seen = __sync_fetch_and_add(&ronin_type_counts[ronin_type], 1);
            if (seen < 4) {
                fprintf(stderr,
                    "RONIN_MULMAT_TYPE type=%d observation=%d batch=%lld src0_extra=%d tiled_taken=%d ith=%d nth=%d\n",
                    ronin_type, seen + 1, (long long) src1->ne[1], src0->extra != NULL,
                    ronin_tiled_taken ? 1 : 0, params->ith, params->nth);
            }
        }
    }
    if (ronin_tiled_taken) {"""
if anchor not in s:
    raise SystemExit("missing exact MUL_MAT tiled caller anchor")
if "RONIN_MULMAT_TYPE type=" not in s:
    s = s.replace(anchor, replacement, 1)

id_anchor = "        if (ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {"
id_replacement = r"""        const bool ronin_tiled_id_taken = ggml_compute_forward_mul_mat_id_tiled(
            params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch);
        {
            static int ronin_id_type_counts[32] = {};
            const int ronin_type = (int) src0->type;
            if (ronin_type >= 0 && ronin_type < 32) {
                const int seen = __sync_fetch_and_add(&ronin_id_type_counts[ronin_type], 1);
                if (seen < 8) {
                    fprintf(stderr,
                        "RONIN_MULMAT_ID_TYPE type=%d observation=%d expert=%lld expert_rows=%lld src0_extra=%d tiled_taken=%d ith=%d nth=%d\n",
                        ronin_type, seen + 1, (long long) cur_a, (long long) cne1,
                        src0->extra != NULL, ronin_tiled_id_taken ? 1 : 0, ith, nth);
                }
            }
        }
        if (ronin_tiled_id_taken) {"""
if id_anchor not in s:
    raise SystemExit("missing exact MUL_MAT_ID tiled caller anchor")
if "RONIN_MULMAT_ID_TYPE type=" not in s:
    s = s.replace(id_anchor, id_replacement, 1)


# Instrument the generic dispatcher before CPU extra-buffer backends can consume
# MUL_MAT / MUL_MAT_ID and bypass the ordinary tiled callers.
generic_anchor = "    // extra_buffer op?\n    if (ggml_cpu_extra_compute_forward(params, tensor)) {"
generic_replacement = r"""    // extra_buffer op?
    const bool ronin_extra_taken = ggml_cpu_extra_compute_forward(params, tensor);
    if ((tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) &&
        tensor->src[0] != NULL && params->ith == 0) {
        static int ronin_generic_counts[2] = {};
        const int slot = tensor->op == GGML_OP_MUL_MAT ? 0 : 1;
        const int seen = __sync_fetch_and_add(&ronin_generic_counts[slot], 1);
        if (seen < 24) {
            const char * ronin_buft_name = tensor->src[0]->buffer
                ? ggml_backend_buft_name(ggml_backend_buffer_get_type(tensor->src[0]->buffer))
                : "(none)";
            fprintf(stderr,
                "RONIN_GENERIC_MATMUL op=%d observation=%d src0_type=%d src1_type=%d src0_extra=%d src0_buffer=%d src0_buft=%s extra_taken=%d ith=%d nth=%d ne0=%lld ne1=%lld ne2=%lld\n",
                (int) tensor->op, seen + 1, (int) tensor->src[0]->type,
                tensor->src[1] ? (int) tensor->src[1]->type : -1,
                tensor->src[0]->extra != NULL, tensor->src[0]->buffer != NULL, ronin_buft_name,
                ronin_extra_taken ? 1 : 0, params->ith, params->nth,
                (long long) tensor->ne[0], (long long) tensor->ne[1], (long long) tensor->ne[2]);
        }
    }
    if (ronin_extra_taken) {"""
if "RONIN_GENERIC_MATMUL op=" not in s:
    if generic_anchor not in s:
        raise SystemExit("missing generic CPU forward extra-buffer anchor")
    s = s.replace(generic_anchor, generic_replacement, 1)

if s == original:
    raise SystemExit("caller instrumentation made no changes")
p.write_text(s)
print("caller_instrumentation=applied")
print("probes=MUL_MAT and MUL_MAT_ID; first observations per tensor type")
