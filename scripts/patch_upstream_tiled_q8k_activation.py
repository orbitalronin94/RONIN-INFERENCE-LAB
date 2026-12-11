#!/usr/bin/env python3
"""Patch llama.cpp tiled Q4_K matmul to reuse a shared Q8_K activation pack.

Reuse is per worker and only across consecutive tiled MUL_MAT nodes. The cache
key includes the exact source tensor/data, conversion workspace, dimensions,
strides, type and worker topology. The graph executor invalidates it at graph
boundaries and across non-MUL_MAT nodes; tiled fallback invalidates it too.
"""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()

def edit(path, replacements):
    source = path.read_text()
    for old, new, label in replacements:
        if new in source:
            continue
        count = source.count(old)
        if count != 1:
            raise SystemExit(f"{path}: {label}: expected one anchor, found {count}")
        source = source.replace(old, new, 1)
        print(f"patched: {label}")
    path.write_text(source)

tiled_cpp = root / "ggml/src/ggml-cpu/tiled/tiled.cpp"
cache = r"""
// Ronin H12-T: per-worker cache for the converted Q8_K activation workspace.
// It is valid only for the immediately following compatible tiled matmul.
struct ronin_tiled_q8k_cache {
    bool valid = false;
    const ggml_tensor * src1 = nullptr;
    const void * src1_data = nullptr;
    const void * wdata = nullptr;
    size_t wsize = 0;
    ggml_type vec_dot_type = GGML_TYPE_COUNT;
    int64_t ne[4] = {};
    size_t nb[4] = {};
    int ith = -1;
    int nth = -1;
};

static thread_local ronin_tiled_q8k_cache ronin_tiled_q8k;

extern "C" void ggml_tiled_activation_cache_invalidate(void) {
    ronin_tiled_q8k.valid = false;
}

static bool ronin_tiled_q8k_matches(
        const ggml_tensor * src1,
        const ggml_compute_params * params,
        ggml_type vec_dot_type) {
    if (!ronin_tiled_q8k.valid ||
        ronin_tiled_q8k.src1 != src1 ||
        ronin_tiled_q8k.src1_data != src1->data ||
        ronin_tiled_q8k.wdata != params->wdata ||
        ronin_tiled_q8k.wsize != params->wsize ||
        ronin_tiled_q8k.vec_dot_type != vec_dot_type ||
        ronin_tiled_q8k.ith != params->ith ||
        ronin_tiled_q8k.nth != params->nth) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        if (ronin_tiled_q8k.ne[i] != src1->ne[i] ||
            ronin_tiled_q8k.nb[i] != src1->nb[i]) {
            return false;
        }
    }
    return true;
}

static void ronin_tiled_q8k_store(
        const ggml_tensor * src1,
        const ggml_compute_params * params,
        ggml_type vec_dot_type) {
    ronin_tiled_q8k.valid = true;
    ronin_tiled_q8k.src1 = src1;
    ronin_tiled_q8k.src1_data = src1->data;
    ronin_tiled_q8k.wdata = params->wdata;
    ronin_tiled_q8k.wsize = params->wsize;
    ronin_tiled_q8k.vec_dot_type = vec_dot_type;
    ronin_tiled_q8k.ith = params->ith;
    ronin_tiled_q8k.nth = params->nth;
    for (int i = 0; i < 4; ++i) {
        ronin_tiled_q8k.ne[i] = src1->ne[i];
        ronin_tiled_q8k.nb[i] = src1->nb[i];
    }
}

"""
edit(tiled_cpp, [
    ('#include <cstring>\n', '#include <cstring>\n#include <cstdio>\n', 'include stdio support'),
    ('// unpack routines for various quant types src0\n', cache + '// unpack routines for various quant types src0\n', 'insert per-worker tiled activation cache'),
    ('    enum ggml_type      const vec_dot_type = ggml_get_type_traits_cpu(src0->type)->vec_dot_type;\n    ggml_from_float_t   const from_float   = ggml_get_type_traits_cpu(vec_dot_type)->from_float;\n',
     '    enum ggml_type      const vec_dot_type = ggml_get_type_traits_cpu(src0->type)->vec_dot_type;\n    ggml_from_float_t   const from_float   = ggml_get_type_traits_cpu(vec_dot_type)->from_float;\n\n    const bool ronin_cache_eligible =\n        src0->type == GGML_TYPE_Q4_K &&\n        src1->type == GGML_TYPE_F32 &&\n        vec_dot_type == GGML_TYPE_Q8_K;\n    const bool ronin_cache_reuse =\n        ronin_cache_eligible && ronin_tiled_q8k_matches(src1, params, vec_dot_type);\n',
     'detect compatible tiled Q4_K activation reuse'),
    ('    if (src1->type != vec_dot_type) {\n        char * wdata = (char *) params->wdata;\n',
     '    if (src1->type != vec_dot_type && !ronin_cache_reuse) {\n        char * wdata = (char *) params->wdata;\n',
     'skip repeated tiled activation conversion'),
    ('    }\n\n    if (ith == 0) {\n        // Every thread starts at ith, so the first unprocessed chunk is nth. This saves a bit of coordination right at the start.\n',
     '    }\n\n    if (ronin_cache_eligible && !ronin_cache_reuse) {\n        ronin_tiled_q8k_store(src1, params, vec_dot_type);\n    } else if (ronin_cache_reuse && ith == 0) {\n        const size_t bytes = ggml_row_size(vec_dot_type, ggml_nelements(src1));\n        std::fprintf(stderr, "RONIN_TILED_Q8K_REUSE hits=1 saved_bytes=%zu ne11=%lld\\n",\n            bytes, (long long) ne11);\n    }\n\n    if (ith == 0) {\n        // Every thread starts at ith, so the first unprocessed chunk is nth. This saves a bit of coordination right at the start.\n',
     'store conversion and report actual reuse'),
    ('    if (params->use_ref) {\n        return false;\n    }\n    if (!ggml_tiled_supported(dst->src[0], dst->src[1])) {\n        return false;\n    }\n    if (!ggml_tiled_min_batch(dst->src[1]->ne[1])) {\n        return false;\n    }\n',
     '    if (params->use_ref) {\n        ggml_tiled_activation_cache_invalidate();\n        return false;\n    }\n    if (!ggml_tiled_supported(dst->src[0], dst->src[1])) {\n        ggml_tiled_activation_cache_invalidate();\n        return false;\n    }\n    if (!ggml_tiled_min_batch(dst->src[1]->ne[1])) {\n        ggml_tiled_activation_cache_invalidate();\n        return false;\n    }\n',
     'invalidate cache when tiled path declines'),
])

header = root / "ggml/src/ggml-cpu/tiled/tiled.h"
edit(header, [
    ('// Amount of wdata to reserve for tiled workspaces\n',
     '// Invalidate the per-worker activation conversion cache at graph/op boundaries.\nvoid ggml_tiled_activation_cache_invalidate(void);\n\n// Amount of wdata to reserve for tiled workspaces\n',
     'declare tiled cache invalidation API'),
])

cpu = root / "ggml/src/ggml-cpu/ggml-cpu.c"
edit(cpu, [
    ('    const struct ggml_cplan  * cplan  = tp->cplan;\n\n#ifdef GGML_USE_CPU_RISCV64_SPACEMIT\n',
     '    const struct ggml_cplan  * cplan  = tp->cplan;\n\n    ggml_tiled_activation_cache_invalidate();\n\n#ifdef GGML_USE_CPU_RISCV64_SPACEMIT\n',
     'invalidate tiled cache at graph start'),
    ('    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {\n        struct ggml_tensor * node = cgraph->nodes[node_n];\n\n        if (ggml_op_is_empty(node->op)) {\n',
     '    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {\n        struct ggml_tensor * node = cgraph->nodes[node_n];\n\n        if (node->op != GGML_OP_MUL_MAT) {\n            ggml_tiled_activation_cache_invalidate();\n        }\n\n        if (ggml_op_is_empty(node->op)) {\n',
     'invalidate tiled cache across non-matmul graph nodes'),
])
print("Applied narrow H12-T tiled activation reuse patch.")
