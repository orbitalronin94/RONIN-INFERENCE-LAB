#!/usr/bin/env python3
"""Summarize paired pristine-upstream vs Ronin V8 full-model A/B."""
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts")
pairs = []
for pair_id in (1, 2, 3):
    variants = {}
    for variant in ("baseline", "v8"):
        path = root / "bench" / f"pair{pair_id}-{variant}.json"
        raw = path.read_text(errors="replace")
        start, end = raw.find("["), raw.rfind("]")
        if start < 0 or end <= start:
            raise SystemExit(f"cannot parse llama-bench JSON: {path}")
        variants[variant] = json.loads(raw[start:end + 1])
    pairs.append((pair_id, variants["baseline"], variants["v8"]))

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
        raise SystemExit(f"missing {'prefill' if prompt else 'decode'} result in llama-bench output")
    return statistics.median(candidates)

pair_rows = []
prefill_ratios, decode_ratios = [], []
for pair_id, baseline, v8 in pairs:
    bpp, vpp = rate(baseline, True), rate(v8, True)
    btg, vtg = rate(baseline, False), rate(v8, False)
    prefill_ratios.append(vpp / bpp)
    decode_ratios.append(vtg / btg)
    pair_rows.append({
        "pair": pair_id,
        "baseline_prefill_tok_s": bpp,
        "v8_prefill_tok_s": vpp,
        "prefill_speedup": vpp / bpp,
        "baseline_decode_tok_s": btg,
        "v8_decode_tok_s": vtg,
        "decode_speedup": vtg / btg,
    })

def read_responses(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row.get("response_text", "").strip()
    return rows

baseline_dir = root / "holdout-baseline"
v8_dir = root / "holdout-v8"
baseline_responses = read_responses(baseline_dir / "responses.jsonl")
v8_responses = read_responses(v8_dir / "responses.jsonl")
common = sorted(set(baseline_responses) & set(v8_responses))
identical = [key for key in common if baseline_responses[key] == v8_responses[key]]
mismatched = [key for key in common if baseline_responses[key] != v8_responses[key]]

baseline = json.loads((baseline_dir / "summary.json").read_text())
v8 = json.loads((v8_dir / "summary.json").read_text())
prefill = statistics.median(prefill_ratios)
decode = statistics.median(decode_ratios)
wall_speedup = float(baseline["median_wall_seconds"]) / float(v8["median_wall_seconds"])
ttft_speedup = float(baseline["median_ttft_seconds"]) / float(v8["median_ttft_seconds"])
rss_delta_mb = float(v8["peak_child_rss_mb"]) - float(baseline["peak_child_rss_mb"])
same_prompt_count = (
    baseline["prompt_count"] == v8["prompt_count"] == 50 and
    baseline["successful_prompts"] == v8["successful_prompts"] == 50 and
    baseline["failed_prompts"] == v8["failed_prompts"] == 0 and
    len(common) == len(baseline_responses) == len(v8_responses) == 50
)
accepted = (
    decode >= 1.02 and prefill >= 0.98 and wall_speedup >= 1.0 and
    ttft_speedup >= 0.98 and rss_delta_mb <= 512 and
    same_prompt_count and not mismatched
)
status = "candidate_win" if accepted else (
    "correctness_divergence" if mismatched or not same_prompt_count
    else "no_win_or_resource_regression"
)
summary = {
    "status": status,
    "upstream_commit": "756aea708a097e27c1aa437c4f1a2059c592ab8a",
    "model": "Qwen3.5-4B-Q4_K_M",
    "pairs": pair_rows,
    "median_prefill_speedup": prefill,
    "median_decode_speedup": decode,
    "holdout_median_wall_speedup": wall_speedup,
    "holdout_median_ttft_speedup": ttft_speedup,
    "baseline_peak_rss_mb": baseline["peak_child_rss_mb"],
    "v8_peak_rss_mb": v8["peak_child_rss_mb"],
    "peak_rss_delta_mb": rss_delta_mb,
    "holdout_prompts_compared": len(common),
    "holdout_identical": len(identical),
    "holdout_mismatched_ids": mismatched,
    "holdout_prompt_count_gate": same_prompt_count,
    "acceptance_rule": "decode >= 1.02x, prefill >= 0.98x, median wall non-regression, TTFT >= 0.98x, RSS delta <= 512 MiB, and all 50 deterministic responses identical",
    "short_gate_passed": accepted,
    "merge_eligible": False,
    "next_gate": "A one-runner full 50-prompt win must be repeated on at least two more independent runners before merge."
}
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
lines = [
    "# Upstream Q4_K V8 scale-cache paired full-model result",
    "",
    f"**Status:** {status}",
    "",
    "| Pair | Baseline prefill | V8 prefill | Prefill ratio | Baseline decode | V8 decode | Decode ratio |",
    "|---:|---:|---:|---:|---:|---:|---:|",
]
for row in pair_rows:
    lines.append(
        f"| {row['pair']} | {row['baseline_prefill_tok_s']:.2f} | {row['v8_prefill_tok_s']:.2f} | {row['prefill_speedup']:.4f}x | "
        f"{row['baseline_decode_tok_s']:.2f} | {row['v8_decode_tok_s']:.2f} | {row['decode_speedup']:.4f}x |"
    )
lines += [
    "",
    f"- Median prefill speedup: **{prefill:.4f}x**",
    f"- Median decode speedup: **{decode:.4f}x**",
    f"- Full-holdout median wall speedup: **{wall_speedup:.4f}x**",
    f"- TTFT median speedup: **{ttft_speedup:.4f}x**",
    f"- Peak RSS delta: **{rss_delta_mb:+.1f} MiB**",
    f"- Deterministic outputs identical: **{len(identical)}/{len(common)}**",
    f"- Short gate passed: **{accepted}**",
    "- Merge eligible: **False** (three independent runner gate remains).",
    "",
    "This is a same-runner, same-model A/B. It is not a win unless all speed, memory and output-parity gates pass.",
]
(root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print((root / "summary.md").read_text())
