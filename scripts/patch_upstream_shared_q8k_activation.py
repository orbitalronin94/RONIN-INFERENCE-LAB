#!/usr/bin/env python3
"""Patch pinned llama.cpp to reuse a Q4_K matmul's Q8_K activation packing.

The optimization is deliberately narrow: same F32 src1 tensor, same Q8_K
conversion layout/workspace, Q4_K weights, decode batch of one, and adjacent
MUL_MAT nodes only. The graph executor invalidates the per-worker cache on
every non-MUL_MAT node and at each graph start. Upstream remains the control.
"""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
path = root / "ggml/src/ggml-cpu/ggml-cpu.c"
source = path.read_text()

def replace_once(old, new, label):
    global source
    if new in source:
        return
    if source.count(old) != 1:
        raise SystemExit(f"{label}: expected one anchor, found {source.count(old)}")
    source = source.replace(old, new, 1)
    print(f"patched: {label}")

def replace_first(old, new, label):
    global source
    if new in source:
        return
    if old not in source:
        raise SystemExit(f"{label}: anchor missing")
    source = source.replace(old, new, 1)
    print(f"patched: {label}")

# Per-thread cache: every worker owns and reuses only its own converted slice.
cache_code = r"""
// Ronin H12: per-worker cache for an immediately reused Q4_K activation pack.
// The graph executor invalidates it across non-MUL_MAT nodes and graph boundaries.
struct ronin_q8k_activation_cache {
    bool valid;
    const struct ggml_tensor * src1;
    const void * src1_data;
    const void * wdata;
    size_t wsize;
    enum ggml_type vec_dot_type;
    int64_t ne[4];
    size_t nb[4];
};

static _Thread_local struct ronin_q8k_activation_cache ronin_q8k_cache;
static _Thread_local uint64_t ronin_q8k_cache_hits;
static _Thread_local uint64_t ronin_q8k_cache_saved_bytes;

static bool ronin_q8k_cache_matches(
        const struct ggml_tensor * src1,
        const struct ggml_compute_params * params,
        enum ggml_type vec_dot_type) {
    if (!ronin_q8k_cache.valid ||
        ronin_q8k_cache.src1 != src1 ||
        ronin_q8k_cache.src1_data != src1->data ||
        ronin_q8k_cache.wdata != params->wdata ||
        ronin_q8k_cache.wsize != params->wsize ||
        ronin_q8k_cache.vec_dot_type != vec_dot_type) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        if (ronin_q8k_cache.ne[i] != src1->ne[i] ||
            ronin_q8k_cache.nb[i] != src1->nb[i]) {
            return false;
        }
    }
    return true;
}

static void ronin_q8k_cache_store(
        const struct ggml_tensor * src1,
        const struct ggml_compute_params * params,
        enum ggml_type vec_dot_type) {
    ronin_q8k_cache.valid = true;
    ronin_q8k_cache.src1 = src1;
    ronin_q8k_cache.src1_data = src1->data;
    ronin_q8k_cache.wdata = params->wdata;
    ronin_q8k_cache.wsize = params->wsize;
    ronin_q8k_cache.vec_dot_type = vec_dot_type;
    for (int i = 0; i < 4; ++i) {
        ronin_q8k_cache.ne[i] = src1->ne[i];
        ronin_q8k_cache.nb[i] = src1->nb[i];
    }
}

"""
replace_once(
    "void ggml_compute_forward_mul_mat(\n",
    cache_code + "void ggml_compute_forward_mul_mat(\n",
    "insert per-thread activation cache",
)

# A tiled operation uses a different workspace layout; invalidate before returning.
replace_once(
"""    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
""",
"""    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {
        ronin_q8k_cache.valid = false;
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
""",
    "invalidate cache on tiled path",
)

# Narrow the cache to the observed decode case: Q4_K weights, F32 activations,
# Q8_K dot inputs, batch=1. The source tensor and workspace must match exactly.
replace_once(
"""    enum ggml_type    const vec_dot_type     = type_traits_cpu[src0->type].vec_dot_type;
    ggml_from_float_t const from_float       = type_traits_cpu[vec_dot_type].from_float;
    int64_t           const vec_dot_num_rows = type_traits_cpu[src0->type].nrows;
""",
"""    enum ggml_type    const vec_dot_type     = type_traits_cpu[src0->type].vec_dot_type;
    ggml_from_float_t const from_float       = type_traits_cpu[vec_dot_type].from_float;
    int64_t           const vec_dot_num_rows = type_traits_cpu[src0->type].nrows;

    const bool ronin_q8k_eligible =
        !params->use_ref &&
        src0->type == GGML_TYPE_Q4_K &&
        src1->type == GGML_TYPE_F32 &&
        vec_dot_type == GGML_TYPE_Q8_K &&
        ne11 == 1;
    if (!ronin_q8k_eligible) {
        ronin_q8k_cache.valid = false;
    }
    const bool ronin_q8k_reuse =
        ronin_q8k_eligible &&
        ronin_q8k_cache_matches(src1, params, vec_dot_type);
""",
    "detect safe Q4_K decode activation reuse",
)

# Skip only the repeated conversion. Keep the existing barrier and matmul path.
replace_first(
"""    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;
""",
"""    if (src1->type != vec_dot_type && !ronin_q8k_reuse) {
        char * wdata = params->wdata;
""",
    "skip duplicate activation conversion in MUL_MAT (not MUL_MAT_ID)",
)

replace_once(
"""    }

    if (ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
""",
"""    }

    if (ronin_q8k_eligible && src1->type != vec_dot_type && !ronin_q8k_reuse) {
        // Each worker caches the exact slice it just packed into its own part of wdata.
        ronin_q8k_cache_store(src1, params, vec_dot_type);
    } else if (ronin_q8k_reuse && ith == 0) {
        ronin_q8k_cache_hits++;
        ronin_q8k_cache_saved_bytes += ggml_row_size(vec_dot_type, ne10) *
            (size_t) ne11 * (size_t) ne12 * (size_t) ne13;
    }

    if (ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
""",
    "store conversion key and count reuse",
)

# Reset each worker's cache at graph start and whenever a non-MUL_MAT node runs.
replace_once(
"""    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
""",
"""    const struct ggml_cplan  * cplan  = tp->cplan;

    ronin_q8k_cache.valid = false;
    ronin_q8k_cache_hits = 0;
    ronin_q8k_cache_saved_bytes = 0;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
""",
    "reset cache at graph start",
)

replace_once(
"""        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
""",
"""        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (node->op != GGML_OP_MUL_MAT) {
            ronin_q8k_cache.valid = false;
        }

        if (ggml_op_is_empty(node->op)) {
""",
    "invalidate cache across other operations",
)

replace_once(
"""    ggml_barrier(state->threadpool);

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
""",
"""    ggml_barrier(state->threadpool);

    if (state->ith == 0 && ronin_q8k_cache_hits > 0) {
        fprintf(stderr, "RONIN_Q8K_REUSE hits=%llu saved_bytes=%llu nodes=%d\\\\n",
            (unsigned long long) ronin_q8k_cache_hits,
            (unsigned long long) ronin_q8k_cache_saved_bytes,
            cgraph->n_nodes);
    }

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
""",
    "report activation reuse counters",
)

path.write_text(source)
print(f"Applied narrow H12 activation-reuse patch to {path}")
