#!/usr/bin/env python3
"""Instrument the pinned llama.cpp Q4_K tiled matmul path; fail closed on source drift."""
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text()
original = s

def include(anchor, value):
    global s
    if value not in s:
        if anchor not in s: raise SystemExit(f"missing include anchor: {anchor}")
        s = s.replace(anchor, anchor + "\n" + value, 1)
include("#include <cstring>", "#include <chrono>\n#include <cstdio>\n#include <atomic>")

profile = r"""
namespace ronin_tiled_profile {
struct BootMarker { BootMarker() { std::fprintf(stderr, "RONIN_TILED_BOOT linked=1\n"); } };
static BootMarker boot_marker;
struct Counters { unsigned long long ns[6] = {}; unsigned long long calls[6] = {}; };
static thread_local Counters counters;
struct Scope {
    int id;
    std::chrono::steady_clock::time_point start;
    explicit Scope(int i) : id(i), start(std::chrono::steady_clock::now()) {}
    ~Scope() {
        counters.ns[id] += (unsigned long long) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
        counters.calls[id]++;
    }
};
}
"""
anchor = "#define UNUSED GGML_UNUSED"
if "namespace ronin_tiled_profile" not in s:
    if anchor not in s: raise SystemExit("missing profile insertion anchor")
    s = s.replace(anchor, anchor + "\n" + profile, 1)

def insert_scope(signature, name, ident):
    global s
    pos = s.find(signature)
    if pos < 0: raise SystemExit(f"missing function signature: {signature}")
    brace = s.find("{", pos)
    if brace < 0: raise SystemExit(f"missing function body: {signature}")
    marker = f"ronin_tiled_profile::Scope _ronin_scope_{name}({ident});"
    if marker not in s: s = s[:brace + 1] + "\n    " + marker + s[brace + 1:]

insert_scope("static void tiled_unpack_src0(const block_q4_K *", "weight_unpack", 1)
insert_scope("static void tiled_unpack_src1_q8_K(", "activation_unpack", 2)
insert_scope("static void tiled_store_window(", "store", 3)

driver = "static void ggml_compute_forward_mul_mat_tiled_driver("
pos = s.find(driver)
if pos < 0: raise SystemExit("missing tiled driver")
brace = s.find("{", pos)
if brace < 0: raise SystemExit("missing tiled driver body")
reset = "ronin_tiled_profile::counters = ronin_tiled_profile::Counters{};"
if reset not in s: s = s[:brace + 1] + "\n    " + reset + s[brace + 1:]

conv_anchor = "    if (src1->type != vec_dot_type) {"
conv_pos = s.find(conv_anchor, brace)
if conv_pos < 0: raise SystemExit("missing driver activation conversion block")
if "_ronin_conversion_scope" not in s:
    s = s[:conv_pos] + s[conv_pos:].replace(conv_anchor, conv_anchor + "\n        ronin_tiled_profile::Scope _ronin_conversion_scope(0);", 1)

end_marker = "\n}\n\n// src0 type dispatch"
end_pos = s.find(end_marker, brace)
if end_pos < 0: raise SystemExit("missing tiled driver end marker")
report = r'''
    std::fprintf(stderr,
        "RONIN_TILED_PROFILE ith=%d conversion_ms=%.3f/%llu weight_unpack_ms=%.3f/%llu "
        "activation_unpack_ms=%.3f/%llu store_ms=%.3f/%llu\n",
        ith,
        ronin_tiled_profile::counters.ns[0] / 1e6, ronin_tiled_profile::counters.calls[0],
        ronin_tiled_profile::counters.ns[1] / 1e6, ronin_tiled_profile::counters.calls[1],
        ronin_tiled_profile::counters.ns[2] / 1e6, ronin_tiled_profile::counters.calls[2],
        ronin_tiled_profile::counters.ns[3] / 1e6, ronin_tiled_profile::counters.calls[3]);
'''
if "RONIN_TILED_PROFILE ith=" not in s: s = s[:end_pos] + report + s[end_pos:]

entry = "bool ggml_compute_forward_mul_mat_tiled("
entry_pos = s.rfind(entry)
if entry_pos < 0: raise SystemExit("missing tiled matmul entry")
entry_brace = s.find("{", entry_pos)
if entry_brace < 0: raise SystemExit("missing tiled matmul entry body")
gate = r'''
    if (dst->src[0]->type == GGML_TYPE_Q4_K) {
        static std::atomic<int> gate_seen{0};
        const int n = gate_seen.fetch_add(1, std::memory_order_relaxed);
        if (n < 12) {
            std::fprintf(stderr,
                "RONIN_TILED_GATE q4k_batch=%lld use_ref=%d enabled_env=%s\n",
                (long long) dst->src[1]->ne[1], params->use_ref,
                getenv("GGML_CPU_TILED_MM") ? getenv("GGML_CPU_TILED_MM") : "(unset)");
        }
    }
'''
if "RONIN_TILED_GATE q4k_batch=" not in s: s = s[:entry_brace + 1] + gate + s[entry_brace + 1:]

accept_anchor = "    return ggml_tiled_matmul_type_dispatch(params, dst);"
accept_pos = s.find(accept_anchor, entry_brace)
if accept_pos < 0: raise SystemExit("missing accepted tiled-dispatch return")
accept = r'''
    if (dst->src[0]->type == GGML_TYPE_Q4_K) {
        static std::atomic<int> accepted{0};
        const int n = accepted.fetch_add(1, std::memory_order_relaxed);
        if (n < 12) {
            std::fprintf(stderr, "RONIN_TILED_ACCEPT q4k_batch=%lld ith=%d nth=%d\n",
                (long long) dst->src[1]->ne[1], params->ith, params->nth);
        }
    }
'''
if "RONIN_TILED_ACCEPT q4k_batch=" not in s: s = s[:accept_pos] + accept + s[accept_pos:]

id_entry = "bool ggml_compute_forward_mul_mat_id_tiled("
id_pos = s.rfind(id_entry)
if id_pos < 0: raise SystemExit("missing tiled MUL_MAT_ID entry")
id_brace = s.find("{", id_pos)
if id_brace < 0: raise SystemExit("missing tiled MUL_MAT_ID body")
id_gate = r'''
    if (dst->src[0]->type == GGML_TYPE_Q4_K) {
        static std::atomic<int> gate_seen{0};
        const int n = gate_seen.fetch_add(1, std::memory_order_relaxed);
        if (n < 32) {
            std::fprintf(stderr,
                "RONIN_TILED_ID_GATE q4k_expert=%lld expert_rows=%lld use_ref=%d enabled_env=%s\\n",
                (long long) cur_a, (long long) cne1, params->use_ref,
                getenv("GGML_CPU_TILED_MM") ? getenv("GGML_CPU_TILED_MM") : "(unset)");
        }
    }
'''
if "RONIN_TILED_ID_GATE q4k_expert=" not in s:
    s = s[:id_brace + 1] + id_gate + s[id_brace + 1:]

id_accept_anchor = "    return ggml_tiled_matmul_type_dispatch(params, dst, expert_rows, cur_a, cne1, scratch);"
id_accept_pos = s.find(id_accept_anchor, id_brace)
if id_accept_pos < 0: raise SystemExit("missing accepted MUL_MAT_ID tiled dispatch return")
id_accept = r'''
    if (dst->src[0]->type == GGML_TYPE_Q4_K) {
        static std::atomic<int> accepted{0};
        const int n = accepted.fetch_add(1, std::memory_order_relaxed);
        if (n < 32) {
            std::fprintf(stderr,
                "RONIN_TILED_ID_ACCEPT q4k_expert=%lld expert_rows=%lld ith=%d nth=%d\\n",
                (long long) cur_a, (long long) cne1, params->ith, params->nth);
        }
    }
'''
if "RONIN_TILED_ID_ACCEPT q4k_expert=" not in s:
    s = s[:id_accept_pos] + id_accept + s[id_accept_pos:]

if s == original: raise SystemExit("instrumentation made no changes")
p.write_text(s)
print("instrumentation=applied")
print("stages=conversion,weight_unpack,activation_unpack,store")
print("gate_probe=enabled (last non-stub implementation)")
