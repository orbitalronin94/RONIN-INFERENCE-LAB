#!/usr/bin/env python3
"""Summarize one instrumented Q4_K tiled-path run; reject missing path evidence."""
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
logs = sorted(root.glob("profile*/llama-server.log"))
if not logs:
    raise SystemExit("FAIL: no profile*/llama-server.log found")

gate_re = re.compile(r"RONIN_TILED_GATE q4k_batch=(\d+) use_ref=(\d+) enabled_env=(\S+)")
accept_re = re.compile(r"RONIN_TILED_ACCEPT q4k_batch=(\d+) ith=(\d+) nth=(\d+)")
id_gate_re = re.compile(r"RONIN_TILED_ID_GATE q4k_expert=(\d+) expert_rows=(\d+) use_ref=(\d+) enabled_env=(\S+)")
id_accept_re = re.compile(r"RONIN_TILED_ID_ACCEPT q4k_expert=(\d+) expert_rows=(\d+) ith=(\d+) nth=(\d+)")
profile_re = re.compile(
    r"RONIN_TILED_PROFILE ith=(\d+) conversion_ms=([\d.]+)/([\d]+) "
    r"weight_unpack_ms=([\d.]+)/([\d]+) activation_unpack_ms=([\d.]+)/([\d]+) "
    r"store_ms=([\d.]+)/([\d]+)"
)
stages = ["conversion", "weight_unpack", "activation_unpack", "store"]
totals = {name: {"thread_ms_sum": 0.0, "calls": 0} for name in stages}
gate_rows, accept_rows, id_gate_rows, id_accept_rows, profile_rows = [], [], [], [], []
for log in logs:
    content = log.read_text(errors="replace")
    gate_rows.extend(gate_re.findall(content))
    accept_rows.extend(accept_re.findall(content))
    id_gate_rows.extend(id_gate_re.findall(content))
    id_accept_rows.extend(id_accept_re.findall(content))
    for match in profile_re.findall(content):
        profile_rows.append(match)
        for i, name in enumerate(stages):
            totals[name]["thread_ms_sum"] += float(match[1 + 2*i])
            totals[name]["calls"] += int(match[2 + 2*i])

result = {
    "logs": [str(p) for p in logs],
    "q4k_gate_observations": len(gate_rows),
    "q4k_accepted_observations": len(accept_rows),
    "q4k_mul_mat_id_gate_observations": len(id_gate_rows),
    "q4k_mul_mat_id_accepted_observations": len(id_accept_rows),
    "profile_worker_records": len(profile_rows),
    "stage_totals": totals,
}
(root / "profile-summary.json").write_text(json.dumps(result, indent=2) + "\n")
lines = [
    "# Q4_K tiled-stage profile",
    "",
    f"- Log files: {len(logs)}",
    f"- Q4_K gate observations: {len(gate_rows)}",
    f"- Q4_K accepted MUL_MAT tiled dispatches: {len(accept_rows)}",
    f"- Q4_K MUL_MAT_ID gate observations: {len(id_gate_rows)}",
    f"- Q4_K accepted MUL_MAT_ID expert dispatches: {len(id_accept_rows)}",
    f"- Per-worker profile records: {len(profile_rows)}",
    "",
    "| Stage | Summed worker ms | Calls |",
    "|---|---:|---:|",
]
for name in stages:
    lines.append(f"| {name} | {totals[name]['thread_ms_sum']:.3f} | {totals[name]['calls']} |")
if not (gate_rows or id_gate_rows) or not (accept_rows or id_accept_rows) or not profile_rows:
    lines += ["", "**FAIL: instrumentation did not prove Q4_K tiled execution and stage output.**"]
    (root / "profile-summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    raise SystemExit(2)
lines += ["", "**PASS: Q4_K tiled dispatch and stage counters were observed.**",
          "", "Times are summed per-thread inclusive stage time, not end-to-end wall time; do not add them as sequential latency."]
(root / "profile-summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
