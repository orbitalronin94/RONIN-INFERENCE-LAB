#!/usr/bin/env python3
"""Summarize paired upstream vs prepared-metadata Q4_K model benchmarks."""
import json
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts")


def read_bench(path):
    raw = path.read_text(encoding="utf-8", errors="replace")
    start, end = raw.find("["), raw.rfind("]")
    if start < 0 or end <= start:
        raise SystemExit(f"cannot parse llama-bench JSON: {path}")
    return json.loads(raw[start:end + 1])


def rate(rows, prompt):
    candidates = []
    for row in rows:
        n_prompt = int(row.get("n_prompt") or 0)
        n_gen = int(row.get("n_gen") or 0)
        if prompt and n_prompt > 0 and n_gen == 0:
            candidates.append(float(row["avg_ts"]))
        if not prompt and n_gen > 0 and n_prompt == 0:
            candidates.append(float(row["avg_ts"]))
    if not candidates:
        key = "pp512" if prompt else "tg128"
        candidates = [float(r["avg_ts"]) for r in rows if key in str(r.get("test", ""))]
    if not candidates:
        raise SystemExit(f"missing {'prefill' if prompt else 'decode'} result")
    return statistics.median(candidates)


def parse_time(path):
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8", errors="replace")
    elapsed = None
    rss_kb = None
    for line in raw.splitlines():
        if "Elapsed (wall clock) time" in line:
            value = line.split("):", 1)[-1].strip()
            parts = value.split(":")
            try:
                if len(parts) == 3:
                    elapsed = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                elif len(parts) == 2:
                    elapsed = int(parts[0]) * 60 + float(parts[1])
                else:
                    elapsed = float(parts[0])
            except ValueError:
                pass
        if "Maximum resident set size (kbytes)" in line:
            try:
                rss_kb = int(line.rsplit(":", 1)[1].strip())
            except ValueError:
                pass
    return {"wall_seconds": elapsed, "max_rss_mb": (rss_kb / 1024.0) if rss_kb is not None else None}


pairs = []
for pair_id in (1, 2, 3):
    baseline = read_bench(root / "bench" / f"pair{pair_id}-baseline.json")
    prepared = read_bench(root / "bench" / f"pair{pair_id}-prepared.json")
    bpp, ppp = rate(baseline, True), rate(prepared, True)
    bdecode, pdecode = rate(baseline, False), rate(prepared, False)
    pairs.append({
        "pair": pair_id,
        "baseline_prefill_tok_s": bpp,
        "prepared_prefill_tok_s": ppp,
        "prefill_speedup": ppp / bpp,
        "baseline_decode_tok_s": bdecode,
        "prepared_decode_tok_s": pdecode,
        "decode_speedup": pdecode / bdecode,
        "baseline_process": parse_time(root / "bench" / f"pair{pair_id}-baseline.time"),
        "prepared_process": parse_time(root / "bench" / f"pair{pair_id}-prepared.time"),
    })

prefill_speedup = statistics.median(p["prefill_speedup"] for p in pairs)
decode_speedup = statistics.median(p["decode_speedup"] for p in pairs)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def read_responses(path):
    rows = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row.get("response_text", "").strip()
    return rows


baseline_holdout = read_json(root / "holdout-baseline" / "summary.json")
prepared_holdout = read_json(root / "holdout-prepared" / "summary.json")
baseline_responses = read_responses(root / "holdout-baseline" / "responses.jsonl")
prepared_responses = read_responses(root / "holdout-prepared" / "responses.jsonl")
common = sorted(set(baseline_responses) & set(prepared_responses))
identical = [key for key in common if baseline_responses[key] == prepared_responses[key]]
mismatched = [key for key in common if baseline_responses[key] != prepared_responses[key]]

baseline_ttft = baseline_holdout.get("p90_ttft_seconds")
prepared_ttft = prepared_holdout.get("p90_ttft_seconds")
ttft_ratio = (prepared_ttft / baseline_ttft) if baseline_ttft and prepared_ttft else None
baseline_startup = baseline_holdout.get("server_startup_seconds")
prepared_startup = prepared_holdout.get("server_startup_seconds")
startup_delta = (prepared_startup - baseline_startup) if baseline_startup is not None and prepared_startup is not None else None
baseline_rss = baseline_holdout.get("peak_child_rss_mb")
prepared_rss = prepared_holdout.get("peak_child_rss_mb")
rss_delta = (prepared_rss - baseline_rss) if baseline_rss is not None and prepared_rss is not None else None

# Loader log reports the metadata-only sidecar size and preparation time.
prep_pattern = re.compile(r"RONIN_Q4K_PREPARED count=(\d+) bytes=(\d+) mib=([0-9.]+) ms=([0-9.]+)")
prep_records = []
for path in list((root / "bench").glob("pair*-prepared.json")) + [root / "holdout-prepared" / "llama-bench.raw.txt", root / "holdout-prepared" / "llama-server.log"]:
    if path.exists():
        for match in prep_pattern.finditer(path.read_text(encoding="utf-8", errors="replace")):
            prep_records.append({
                "tensors": int(match.group(1)),
                "metadata_bytes": int(match.group(2)),
                "metadata_mib": float(match.group(3)),
                "prepare_ms": float(match.group(4)),
            })
prep_summary = None
if prep_records:
    prep_summary = {
        "prepared_tensors": max(x["tensors"] for x in prep_records),
        "metadata_mib": max(x["metadata_mib"] for x in prep_records),
        "prepare_ms_median": statistics.median(x["prepare_ms"] for x in prep_records),
        "runs_found": len(prep_records),
    }

outputs_identical = len(common) == len(baseline_responses) == len(prepared_responses) and not mismatched
candidate_logs = [
    root / "holdout-prepared" / "llama-server.log",
    root / "holdout-prepared" / "llama-bench.raw.txt",
    *sorted((root / "bench").glob("pair*-prepared.time")),
]
prepared_dot_hit = any(
    path.exists() and "RONIN_Q4K_PREPARED_DOT_HIT" in path.read_text(encoding="utf-8", errors="replace")
    for path in candidate_logs
)
prepared_path_proven = prep_summary is not None and prepared_dot_hit
ttft_ok = ttft_ratio is None or ttft_ratio <= 1.10
startup_ok = startup_delta is None or startup_delta <= 2.0
rss_ok = rss_delta is None or rss_delta <= 512.0
resources_available = all(value is not None for value in (baseline_ttft, prepared_ttft, baseline_startup, prepared_startup, baseline_rss, prepared_rss))
accepted = decode_speedup >= 1.02 and prefill_speedup >= 0.98 and outputs_identical and prepared_path_proven and resources_available and ttft_ok and startup_ok and rss_ok
status = "invalid_no_kernel_dispatch" if not prepared_path_proven else (
    "short_gate_passed" if accepted else (
        "correctness_divergence" if mismatched or not outputs_identical else "no_win_or_resource_regression"
    )
)

summary = {
    "status": status,
    "upstream_commit": "756aea708a097e27c1aa437c4f1a2059c592ab8a",
    "model": "Qwen3.5-4B-Q4_K_M",
    "pairs": pairs,
    "median_prefill_speedup": prefill_speedup,
    "median_decode_speedup": decode_speedup,
    "holdout_prompts_compared": len(common),
    "holdout_identical": len(identical),
    "holdout_mismatched_ids": mismatched,
    "baseline_server": {
        "startup_seconds": baseline_startup,
        "p90_ttft_seconds": baseline_ttft,
        "p90_wall_seconds": baseline_holdout.get("p90_wall_seconds"),
        "peak_child_rss_mb": baseline_rss,
    },
    "prepared_server": {
        "startup_seconds": prepared_startup,
        "p90_ttft_seconds": prepared_ttft,
        "p90_wall_seconds": prepared_holdout.get("p90_wall_seconds"),
        "peak_child_rss_mb": prepared_rss,
    },
    "server_ttft_p90_ratio": ttft_ratio,
    "server_startup_delta_seconds": startup_delta,
    "peak_rss_delta_mb": rss_delta,
    "prepared_metadata": prep_summary,
    "prepared_dot_dispatch_proven": prepared_dot_hit,
    "prepared_path_proven": prepared_path_proven,
    "resources_available": resources_available,
    "short_gate_passed": accepted,
    "merge_eligible": False,
    "next_gate": "A short-gate win still requires the complete 50-prompt holdout and at least three independent runner executions before merge.",
}
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

lines = [
    "# Upstream Q4_K prepared-metadata paired result",
    "",
    f"**Status:** {status}",
    "",
    "| Pair | Baseline prefill | Prepared prefill | Ratio | Baseline decode | Prepared decode | Ratio |",
    "|---:|---:|---:|---:|---:|---:|---:|",
]
for row in pairs:
    lines.append(
        f"| {row['pair']} | {row['baseline_prefill_tok_s']:.2f} | {row['prepared_prefill_tok_s']:.2f} | {row['prefill_speedup']:.4f}x | "
        f"{row['baseline_decode_tok_s']:.2f} | {row['prepared_decode_tok_s']:.2f} | {row['decode_speedup']:.4f}x |"
    )
lines += [
    "",
    f"- Median prefill speedup: **{prefill_speedup:.4f}x**",
    f"- Median decode speedup: **{decode_speedup:.4f}x**",
    f"- Identical persistent-server outputs: **{len(identical)}/{len(common)}**",
    f"- p90 TTFT ratio: **{ttft_ratio if ttft_ratio is not None else 'not reported'}**",
    f"- Server startup delta: **{startup_delta if startup_delta is not None else 'not reported'} seconds**",
    f"- Peak RSS delta: **{rss_delta if rss_delta is not None else 'not reported'} MiB**",
    f"- Prepared metadata: **{prep_summary if prep_summary is not None else 'loader log not found'}**",
    f"- Prepared dot dispatch observed: **{prepared_dot_hit}**",
    f"- Prepared path proven: **{prepared_path_proven}**",
    f"- Short gate passed: **{accepted}**",
    "- Merge eligible: **False** (full 50-prompt and three-runner gates remain).",
    "",
    "The sidecar stores 16 scale/min bytes per Q4_K block; canonical GGUF Q4 payload bytes remain unchanged.",
]
(root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print((root / "summary.md").read_text())
