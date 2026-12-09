#!/usr/bin/env python3
"""Summarize paired upstream-vs-Ronin Q4_K VNNI measurements."""
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts")
pairs = []
for pair_id in (1, 2, 3):
    variants = {}
    for variant in ("baseline", "vnni"):
        path = root / "bench" / f"pair{pair_id}-{variant}.json"
        raw = path.read_text(errors="replace")
        start, end = raw.find("["), raw.rfind("]")
        if start < 0 or end <= start:
            raise SystemExit(f"cannot parse llama-bench JSON: {path}")
        rows = json.loads(raw[start:end + 1])
        variants[variant] = rows
    pairs.append((pair_id, variants["baseline"], variants["vnni"]))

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
        # Some llama-bench revisions encode the test name instead of n_prompt/n_gen.
        key = "pp512" if prompt else "tg128"
        candidates = [float(r["avg_ts"]) for r in rows if key in str(r.get("test", ""))]
    if not candidates:
        raise SystemExit(f"missing {'prefill' if prompt else 'decode'} result in llama-bench output")
    return statistics.median(candidates)

prefill_ratios, decode_ratios = [], []
pair_rows = []
for pair_id, baseline, vnni in pairs:
    bpp, vpp = rate(baseline, True), rate(vnni, True)
    btg, vtg = rate(baseline, False), rate(vnni, False)
    prefill_ratios.append(vpp / bpp)
    decode_ratios.append(vtg / btg)
    pair_rows.append({
        "pair": pair_id,
        "baseline_prefill_tok_s": bpp,
        "vnni_prefill_tok_s": vpp,
        "prefill_speedup": vpp / bpp,
        "baseline_decode_tok_s": btg,
        "vnni_decode_tok_s": vtg,
        "decode_speedup": vtg / btg,
    })

def read_responses(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row.get("response_text", "").strip()
    return rows

baseline_responses = read_responses(root / "holdout-baseline" / "responses.jsonl")
vnni_responses = read_responses(root / "holdout-vnni" / "responses.jsonl")
common = sorted(set(baseline_responses) & set(vnni_responses))
identical = [key for key in common if baseline_responses[key] == vnni_responses[key]]
mismatched = [key for key in common if baseline_responses[key] != vnni_responses[key]]
prefill = statistics.median(prefill_ratios)
decode = statistics.median(decode_ratios)
accepted = decode >= 1.02 and prefill >= 0.98 and len(common) == len(baseline_responses) == len(vnni_responses) and not mismatched
status = "candidate_win" if accepted else ("correctness_divergence" if mismatched or len(common) != len(baseline_responses) or len(common) != len(vnni_responses) else "no_win_or_prefill_regression")
summary = {
    "status": status,
    "upstream_commit": "756aea708a097e27c1aa437c4f1a2059c592ab8a",
    "model": "Qwen3.5-4B-Q4_K_M",
    "pairs": pair_rows,
    "median_prefill_speedup": prefill,
    "median_decode_speedup": decode,
    "holdout_prompts_compared": len(common),
    "holdout_identical": len(identical),
    "holdout_mismatched_ids": mismatched,
    "acceptance_rule": "decode >= 1.02x, prefill >= 0.98x, and every selected deterministic smoke response identical",
    "short_gate_passed": accepted,
    "merge_eligible": False,
    "next_gate": "A short-gate win still requires the complete 50-prompt holdout and at least three independent runner executions before merge."
}
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
lines = [
    "# Upstream Q4_K VNNI paired result",
    "",
    f"**Status:** {status}",
    "",
    "| Pair | Baseline prefill | VNNI prefill | Prefill ratio | Baseline decode | VNNI decode | Decode ratio |",
    "|---:|---:|---:|---:|---:|---:|---:|",
]
for row in pair_rows:
    lines.append(
        f"| {row['pair']} | {row['baseline_prefill_tok_s']:.2f} | {row['vnni_prefill_tok_s']:.2f} | {row['prefill_speedup']:.4f}x | "
        f"{row['baseline_decode_tok_s']:.2f} | {row['vnni_decode_tok_s']:.2f} | {row['decode_speedup']:.4f}x |"
    )
lines += [
    "",
    f"- Median prefill speedup: **{prefill:.4f}x**",
    f"- Median decode speedup: **{decode:.4f}x**",
    f"- Deterministic smoke outputs identical: **{len(identical)}/{len(common)}**",
    f"- Short gate passed: **{accepted}**",
    "- Merge eligible: **False** (full 50-prompt and three-runner gates remain).",
    "",
    "This is a pinned, same-runner, same-model A/B. It is not a win unless the acceptance rule passes.",
]
(root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print((root / "summary.md").read_text())
