#!/usr/bin/env python3
"""Inject a low-frequency, graph-synchronous CPU op profiler into pinned llama.cpp.

This is diagnostic-only. It samples one graph out of 64, times each executed
GGML node on worker 0 through the node barrier, and prints the top 8 op types.
The measurements include barrier wait and are not benchmark timings.
"""
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("upstream", type=Path)
args = parser.parse_args()

path = args.upstream / "ggml/src/ggml-cpu/ggml-cpu.c"
source = path.read_text()
anchor = "static thread_ret_t ggml_graph_compute_thread(void * data) {"
if source.count(anchor) != 1:
    raise SystemExit("Expected exactly one ggml_graph_compute_thread definition")

# Per-worker local arrays; only worker 0 updates/reads its copy.
marker = "    const struct ggml_cplan  * cplan  = tp->cplan;\n"
if source.count(marker) != 1:
    raise SystemExit("Could not locate graph-compute local declarations")
injection = marker + """
    // RONIN diagnostic profiler: worker 0 records graph-synchronous node time.
    uint64_t ronin_op_us[GGML_OP_COUNT] = {0};
    uint32_t ronin_op_count[GGML_OP_COUNT] = {0};
    int64_t ronin_last_start_us = 0;
    enum ggml_op ronin_last_op = GGML_OP_NONE;
    static uint64_t ronin_graph_sequence = 0;
    const uint64_t ronin_graph_id = state->ith == 0 ? ronin_graph_sequence : 0;
    const bool ronin_sample_graph = state->ith == 0 && ((ronin_graph_id % 64) == 0);
    const int64_t ronin_graph_start_us = ronin_sample_graph ? ggml_time_us() : 0;
"""
source = source.replace(marker, injection, 1)

# Start each node's interval immediately before fusion/dispatch.
marker = "        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time\n"
if source.count(marker) != 1:
    raise SystemExit("Could not locate node dispatch point")
source = source.replace(marker, """        const int64_t ronin_node_start_us = ronin_sample_graph ? ggml_time_us() : 0;

""" + marker, 1)

# Accumulate after the existing barrier, so non-final nodes include all workers'
# completion and barrier wait. The final node is accumulated after the final barrier.
marker = """        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
"""
if source.count(marker) != 1:
    raise SystemExit("Could not locate per-node barrier")
replacement = marker + """
        if (ronin_sample_graph) {
            if (node_n + 1 < cgraph->n_nodes) {
                const uint64_t ronin_node_us = (uint64_t) (ggml_time_us() - ronin_node_start_us);
                ronin_op_us[node->op] += ronin_node_us;
                ronin_op_count[node->op]++;
                if (node->op == GGML_OP_MUL_MAT && node->src[0] != NULL && node->src[1] != NULL) {
                    const struct ggml_tensor * a = node->src[0];
                    const struct ggml_tensor * b = node->src[1];
                    fprintf(stderr, "RONIN_MULMAT graph=%llu node=%d src0=%s src1=%s dst=%s bptr=%p bdata=%p a=%lld,%lld,%lld,%lld b=%lld,%lld,%lld,%lld d=%lld,%lld,%lld,%lld wall_us=%llu\\n",
                        (unsigned long long) ronin_graph_id, node_n,
                        ggml_type_name(a->type), ggml_type_name(b->type), ggml_type_name(node->type),
                        (void *) b, b->data,
                        (long long) a->ne[0], (long long) a->ne[1], (long long) a->ne[2], (long long) a->ne[3],
                        (long long) b->ne[0], (long long) b->ne[1], (long long) b->ne[2], (long long) b->ne[3],
                        (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2], (long long) node->ne[3],
                        (unsigned long long) ronin_node_us);
                }
            } else {
                ronin_last_start_us = ronin_node_start_us;
                ronin_last_op = node->op;
            }
        }
"""
source = source.replace(marker, replacement, 1)

# Add report after the existing final barrier.
marker = """    ggml_barrier(state->threadpool);

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
"""
if source.count(marker) != 1:
    raise SystemExit("Could not locate final graph barrier")
replacement = """    ggml_barrier(state->threadpool);

    if (state->ith == 0) {
        if (ronin_sample_graph) {
            if (ronin_last_start_us != 0) {
            ronin_op_us[ronin_last_op] += (uint64_t) (ggml_time_us() - ronin_last_start_us);
            ronin_op_count[ronin_last_op]++;
        }
            fprintf(stderr, "RONIN_OP_PROFILE graph=%llu nodes=%d wall_us=%llu\\n",
                    (unsigned long long) ronin_graph_id, cgraph->n_nodes,
                    (unsigned long long) (ggml_time_us() - ronin_graph_start_us));
            bool emitted[GGML_OP_COUNT] = {false};
            for (int rank = 0; rank < 8; ++rank) {
                int best = -1;
                for (int op = 1; op < GGML_OP_COUNT; ++op) {
                    if (!emitted[op] && ronin_op_count[op] > 0 &&
                        (best < 0 || ronin_op_us[op] > ronin_op_us[best])) {
                        best = op;
                    }
                }
                if (best < 0) break;
                emitted[best] = true;
                fprintf(stderr, "RONIN_OP_PROFILE_OP op=%s count=%u wall_us=%llu\\n",
                        ggml_op_name((enum ggml_op) best), ronin_op_count[best],
                        (unsigned long long) ronin_op_us[best]);
            }
        }
        ronin_graph_sequence++;
    }

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
"""
source = source.replace(marker, replacement, 1)

path.write_text(source)
print(f"Instrumented {path}: graph-synchronous per-op wall timings, sampled 1/64 graphs.")
