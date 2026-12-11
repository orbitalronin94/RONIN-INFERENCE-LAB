#!/usr/bin/env python3
"""Fail-closed stage profiler for llama.cpp Q4_K tiled CPU matmul; emits per-thread stage totals."""
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
original = s

def add_include(needle, line):
    global s
    if line not in s:
        if needle not in s:
            raise SystemExit(f"missing include anchor: {needle}")
        s = s.replace(needle, needle + "\n" + line, 1)

add_include('#include <cstring>', '#include <chrono>\n#include <cstdio>')

profile = r"""
namespace ronin_tiled_profile {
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
anchor = '#define UNUSED GGML_UNUSED'
if 'namespace ronin_tiled_profile' not in s:
    if anchor not in s: raise SystemExit("missing profile insertion anchor")
    s = s.replace(anchor, anchor + "\n" + profile, 1)

def scope(signature, label, ident):
    global s
    pos = s.find(signature)
    if pos < 0: raise SystemExit(f"missing function signature: {signature}")
    brace = s.find('{', pos)
    if brace < 0: raise SystemExit(f"missing body: {signature}")
    marker = f'ronin_tiled_profile::Scope _ronin_scope_{label}({ident});'
    if marker not in s:
        s = s[:brace+1] + "\n    " + marker + s[brace+1:]

# Stage timers are inclusive only within their own leaf function; they do not
# wrap the driver, so categories can be compared without parent/child double count.
scope('static void tiled_unpack_src0(const block_q4_K *', 'weight_unpack', 0)
scope('static void tiled_unpack_src1_q8_K(', 'activation_unpack', 1)
scope('static void tiled_repack_src0(', 'weight_repack', 2)
scope('static void tiled_repack_src1(', 'activation_repack', 3)
scope('static void tiled_run_microtile(', 'microkernel', 4)
scope('static void tiled_store_window(', 'store', 5)

marker = '\n}\n\n// src0 type dispatch, shared by MUL_MAT and MUL_MAT_ID'
if marker not in s:
    # Be tolerant of comment wording but never guess a closing brace.
    marker = '\n}\n\n// src0 type dispatch'
if marker not in s:
    raise SystemExit("missing tiled-driver end marker")
report = r'''
    std::fprintf(stderr,
        "RONIN_TILED_PROFILE ith=%d weight_unpack_ms=%.3f/%llu activation_unpack_ms=%.3f/%llu "
        "weight_repack_ms=%.3f/%llu activation_repack_ms=%.3f/%llu microkernel_ms=%.3f/%llu store_ms=%.3f/%llu\\n",
        ith,
        ronin_tiled_profile::counters.ns[0] / 1e6, ronin_tiled_profile::counters.calls[0],
        ronin_tiled_profile::counters.ns[1] / 1e6, ronin_tiled_profile::counters.calls[1],
        ronin_tiled_profile::counters.ns[2] / 1e6, ronin_tiled_profile::counters.calls[2],
        ronin_tiled_profile::counters.ns[3] / 1e6, ronin_tiled_profile::counters.calls[3],
        ronin_tiled_profile::counters.ns[4] / 1e6, ronin_tiled_profile::counters.calls[4],
        ronin_tiled_profile::counters.ns[5] / 1e6, ronin_tiled_profile::counters.calls[5]);
'''
if 'RONIN_TILED_PROFILE ith=' not in s:
    s = s.replace(marker, report + marker, 1)

if s == original:
    raise SystemExit("no changes applied")
p.write_text(s)
print("instrumentation=applied")
print("stages=weight_unpack,activation_unpack,weight_repack,activation_repack,microkernel,store")
