#!/usr/bin/env python3
"""Compare five paired full-model H12 activation-reuse runs."""
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts")
pairs = []
all_ok = True

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

for pair in range(1, 6):
    base_dir = root / f"pair{pair}-baseline"
    cand_dir = root / f"pair{pair}-candidate"
    base = read_json(base_dir / "summary.json")
    cand = read_json(cand_dir / "summary.json")
    base_rows = read_jsonl(base_dir / "responses.jsonl")
    cand_rows = read_jsonl(cand_dir / "responses.jsonl")

    base_text = [(r.get("id"), r.get("response_text"), r.get("exit_code")) for r in base_rows]
    cand_text = [(r.get("id"), r.get("response_text"), r.get("exit_code")) for r in cand_rows]
    parity = base_text == cand_text
    complete = all(
        s.get("status") == "completed" and
        s.get("prompt_count") == 50 and
        s.get("successful_prompts") == 50 and
        s.get("failed_prompts") == 0
        for s in (base, cand)
    )
    same_model = base.get("model_sha256") == cand.get("model_sha256") and \
        base.get("model_sha256") == "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14"

    import re
    log_text = (cand_dir / "llama-server.log").read_text(encoding="utf-8", errors="replace")
    reuse_events = re.findall(r"RONIN_TILED_Q8K_REUSE hits=(\d+) saved_bytes=(\d+)", log_text)
    reuse_hits = sum(int(h) for h, _ in reuse_events)
    reuse_saved_bytes = sum(int(b) for _, b in reuse_events)

    def ratio(a, b):
        return round(a / b, 5) if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a > 0 and b > 0 else None

    row = {
        "pair": pair,
        "complete": complete,
        "same_model": same_model,
        "exact_response_parity": parity,
        "candidate_q8k_reuse_hits": reuse_hits,
        "candidate_q8k_reuse_saved_bytes": reuse_saved_bytes,
        "candidate_q8k_reuse_events": len(reuse_events),
        "baseline_decode_tok_s": base.get("median_decode_tokens_per_second"),
        "candidate_decode_tok_s": cand.get("median_decode_tokens_per_second"),
        "decode_speedup": ratio(cand.get("median_decode_tokens_per_second"), base.get("median_decode_tokens_per_second")),
        "baseline_prefill_tok_s": base.get("median_prefill_tokens_per_second"),
        "candidate_prefill_tok_s": cand.get("median_prefill_tokens_per_second"),
        "prefill_speedup": ratio(cand.get("median_prefill_tokens_per_second"), base.get("median_prefill_tokens_per_second")),
        "baseline_median_wall_s": base.get("median_wall_seconds"),
        "candidate_median_wall_s": cand.get("median_wall_seconds"),
        "wall_speedup": ratio(base.get("median_wall_seconds"), cand.get("median_wall_seconds")),
        "baseline_median_ttft_s": base.get("median_ttft_seconds"),
        "candidate_median_ttft_s": cand.get("median_ttft_seconds"),
        "baseline_peak_rss_mb": base.get("peak_child_rss_mb"),
        "candidate_peak_rss_mb": cand.get("peak_child_rss_mb"),
    }
    pairs.append(row)
    all_ok = all_ok and complete and same_model and parity and reuse_hits > 0

def geometric_mean(values):
    valid = [v for v in values if isinstance(v, (int, float)) and v > 0]
    return round(math.exp(sum(math.log(v) for v in valid) / len(valid)), 5) if valid else None

summary = {
    "hypothesis": "H12-T: reuse Q8_K activation conversion in consecutive tiled Q4_K matmuls sharing the exact F32 src1 tensor",
    "pairs": pairs,
    "all_pairs_complete_same_model_exact_parity_and_h12_active": all_ok,
    "geometric_mean_decode_speedup": geometric_mean([p["decode_speedup"] for p in pairs]),
    "geometric_mean_prefill_speedup": geometric_mean([p["prefill_speedup"] for p in pairs]),
    "geometric_mean_wall_speedup": geometric_mean([p["wall_speedup"] for p in pairs]),
    "promotion_rule": "No promotion unless all five pairs complete with exact response parity and the repeated full-model speed result is positive without material prefill, TTFT or RSS regression.",
}
(root / "h12-tiled-comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

lines = [
    "# H12-T tiled Q8_K activation — full-model paired A/B",
    "",
    f"All pairs complete, same model and exact response parity: **{all_ok}**",
    f"Geometric mean decode speedup: **{summary['geometric_mean_decode_speedup']}×**",
    f"Geometric mean prefill speedup: **{summary['geometric_mean_prefill_speedup']}×**",
    f"Geometric mean median-wall speedup: **{summary['geometric_mean_wall_speedup']}×**",
    "",
    "| Pair | Exact parity | Decode speedup | Prefill speedup | Wall speedup | Base decode | Candidate decode |",
    "|---:|:---:|---:|---:|---:|---:|---:|",
]
for p in pairs:
    lines.append(
        f"| {p['pair']} | {p['exact_response_parity']} (hits {p['candidate_q8k_reuse_hits']}) | "
        f"{p['decode_speedup']}× | {p['prefill_speedup']}× | {p['wall_speedup']}× | "
        f"{p['baseline_decode_tok_s']} | {p['candidate_decode_tok_s']} |"
    )
lines += ["", "The profile is diagnostic; only these paired full-model results determine whether H12 is retained.", ""]
(root / "h12-tiled-comparison.md").write_text("\n".join(lines), encoding="utf-8")

print(json.dumps(summary, indent=2))
if not all_ok:
    raise SystemExit("H12-T tiled A/B invalid: incomplete run, model mismatch, response mismatch, or H12 had zero reuse hits")
