#!/usr/bin/env python3
"""Summarize paired full-model A/B with GGML_CPU_TILED_MM enabled/disabled."""
import argparse
import json
import statistics
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(a, b):
    return a / b if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    root = args.artifacts
    pairs = []
    print("# Q4_K tiled-path full-model A/B")
    print()
    print("Speedup > 1.0 means tiled-on is faster. Same pinned model/host/build; 50 prompts per condition.")
    print()
    print("| Pair | Wall speedup | Decode speedup | Prefill speedup | TTFT speedup | Exact output parity | Failures on/off |")
    print("|---:|---:|---:|---:|:---:|:---:|---:|")
    for n in range(1, args.repeats + 1):
        on_dir, off_dir = root / f"pair{n}-tiled_on", root / f"pair{n}-tiled_off"
        on_path, off_path = on_dir / "summary.json", off_dir / "summary.json"
        if not on_path.exists() or not off_path.exists():
            print(f"| {n} | MISSING | MISSING | MISSING | MISSING | no | unknown |")
            continue
        on, off = load(on_path), load(off_path)
        on_rows = {r["id"]: r for r in map(json.loads, (on_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()) if r.get("id")}
        off_rows = {r["id"]: r for r in map(json.loads, (off_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()) if r.get("id")}
        parity = set(on_rows) == set(off_rows) and all(on_rows[k].get("response_text") == off_rows[k].get("response_text") for k in on_rows)
        wall = ratio(off.get("median_wall_seconds"), on.get("median_wall_seconds"))
        decode = ratio(on.get("median_decode_tokens_per_second"), off.get("median_decode_tokens_per_second"))
        prefill = ratio(on.get("median_prefill_tokens_per_second"), off.get("median_prefill_tokens_per_second"))
        ttft = ratio(off.get("median_ttft_seconds"), on.get("median_ttft_seconds"))
        def fmt(x): return f"{x:.4f}x" if x is not None else "n/a"
        print(f"| {n} | {fmt(wall)} | {fmt(decode)} | {fmt(prefill)} | {fmt(ttft)} | {'yes' if parity else 'NO'} | {on.get('failed_prompts', '?')}/{off.get('failed_prompts', '?')} |")
        pairs.append({"wall": wall, "decode": decode, "prefill": prefill, "ttft": ttft, "parity": parity,
                      "failures": on.get("failed_prompts", 1) + off.get("failed_prompts", 1)})
    print()
    for key, label in (("wall", "wall"), ("decode", "decode"), ("prefill", "prefill"), ("ttft", "TTFT")):
        values = [p[key] for p in pairs if p[key] is not None]
        if values:
            print(f"- Median paired {label} speedup: {statistics.median(values):.4f}x")
    complete = len(pairs) == args.repeats and all(p["parity"] and p["failures"] == 0 for p in pairs)
    wall_values = [p["wall"] for p in pairs if p["wall"] is not None]
    decode_values = [p["decode"] for p in pairs if p["decode"] is not None]
    if wall_values:
        print(f"- Paired wall wins: {sum(v > 1.0 for v in wall_values)}/{len(wall_values)}")
    if decode_values:
        print(f"- Paired decode wins: {sum(v > 1.0 for v in decode_values)}/{len(decode_values)}")
    print(f"- Correctness/completeness: {'PASS' if complete else 'INCOMPLETE OR FAIL'}")
    print("- This is a path-isolation experiment, not a Ronin speedup claim.")
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
