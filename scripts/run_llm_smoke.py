#!/usr/bin/env python3
"""Legacy per-prompt llama-cli runner; retained for manual diagnostics only.
The persistent llama-server workflow is the full-model benchmark path.
"""
"""Run a reproducible CPU smoke benchmark; preserve raw model outputs."""
import argparse
import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def run(cmd, timeout):
    started = time.perf_counter()
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                       timeout=timeout)
    return p.returncode, p.stdout, time.perf_counter() - started


def run_cli(cmd, timeout):
    """Keep generated text separate from runtime diagnostics."""
    started = time.perf_counter()
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                       timeout=timeout)
    return p.returncode, p.stdout, p.stderr, time.perf_counter() - started

def parse_rate(output, label):
    """Read llama.cpp diagnostic timings or the compact --simple-io summary."""
    # --simple-io emits: [ Prompt: 274.9 t/s | Generation: 60.8 t/s ]
    summary_label = "Prompt" if label == "prompt eval time" else "Generation"
    summary = re.search(
        rf"{summary_label}:\s*([0-9]+(?:[.][0-9]+)?)\s*t/s",
        output, re.IGNORECASE,
    )
    if summary:
        return float(summary.group(1))
    # Fallback for verbose llama.cpp diagnostics.
    for line in output.splitlines():
        if label not in line:
            continue
        if label == "eval time" and "prompt eval time" in line:
            continue
        match = re.search(
            r"([0-9]+(?:[.][0-9]+)?)\s*tokens per second",
            line, re.IGNORECASE,
        )
        if match:
            return float(match.group(1))
    return None


def sanitize_model_output(raw):
    """Remove private reasoning traces; keep only text after a closed trace."""
    text = raw
    for opening, closing in (("[Start thinking]", "[End thinking]"), ("<think>", "</think>"), ("<|thinking|>", "<|/thinking|>")):
        if opening in text:
            before, after = text.split(opening, 1)
            text = before + after.split(closing, 1)[1] if closing in after else before
    lower = text.lower()
    if "thinking process:" in lower:
        text = text[:lower.index("thinking process:")]
    return text

def extract_response(raw, prompt):
    """Separate assistant text from the CLI banner, echoed prompt and timing footer."""
    pos = raw.rfind(prompt)
    body = raw[pos + len(prompt):] if pos >= 0 else raw
    body = re.sub(r"\[\s*Prompt:.*?Generation:.*?\]\s*", "", body, flags=re.DOTALL)
    body = re.sub(r"\n?\s*Exiting\.{1,3}\s*$", "", body)
    return body.strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--llama-cli", required=True)
    ap.add_argument("--llama-bench", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-items", type=int, default=0, help="0 runs the complete holdout")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--context-size", type=int, default=2048)
    ap.add_argument("--output", default="artifacts/llm-smoke")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model = Path(args.model)
    if not model.is_file():
        raise SystemExit(f"model file missing: {model}")

    rows = [json.loads(line) for line in Path(args.holdout).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_items < 0:
        raise SystemExit("--max-items must be >= 0")
    if args.max_items == 0:
        selected = rows
    else:
        # Deterministic breadth-first sample: one prompt per category, then fill in.
        selected, seen = [], set()
        for row in rows:
            if row["category"] not in seen:
                selected.append(row)
                seen.add(row["category"])
            if len(selected) == args.max_items:
                break
        if len(selected) < args.max_items:
            selected.extend(r for r in rows if r not in selected and len(selected) < args.max_items)

    manifest = {
        "schema_version": 1,
        "run_type": "full_holdout" if len(selected) == len(rows) else "pilot_smoke_not_full_holdout",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_count": os.cpu_count(),
        "threads": args.threads,
        "engine": "llama.cpp",
        "engine_revision": os.getenv("RONIN_ENGINE_COMMIT", "unknown"),
        "model_repo": os.getenv("RONIN_MODEL_REPO", "unknown"),
        "model_revision": os.getenv("RONIN_MODEL_REVISION", "unknown"),
        "model_quantization": os.getenv("RONIN_MODEL_QUANT", "unknown"),
        "model_license": os.getenv("RONIN_MODEL_LICENSE", "unknown"),
        "model_file": str(model),
        "model_bytes": model.stat().st_size,
        "model_sha256": sha256(model),
        "items": [r["id"] for r in selected],
        "max_new_tokens": args.max_new_tokens,
        "context_size": args.context_size,
        "temperature": 0,
        "seed": 424242,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    bench_cmd = [args.llama_bench, "-m", str(model), "-p", "512", "-n", "128",
                 "-t", str(args.threads), "-r", "3", "-o", "json"]
    code, bench_output, bench_seconds = run(bench_cmd, timeout=3600)
    (out / "llama-bench.raw.txt").write_text(bench_output, encoding="utf-8")
    (out / "llama-bench.exit-code.txt").write_text(str(code) + "\n", encoding="utf-8")
    if code != 0:
        raise SystemExit(f"llama-bench failed ({code}); see raw artifact")
    bench_rows = []
    try:
        start, end = bench_output.find("["), bench_output.rfind("]")
        if start >= 0 and end > start:
            bench_rows = json.loads(bench_output[start:end + 1])
    except json.JSONDecodeError:
        bench_rows = []
    (out / "llama-bench.json").write_text(
        json.dumps(bench_rows, indent=2) + "\n", encoding="utf-8"
    )
    manifest["llama_bench_wall_seconds"] = bench_seconds
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    outputs = []
    for row in selected:
        prompt = (
            "Responde en español con la solución final directamente. No muestres razonamiento interno "
            "ni pasos privados; ofrece solo una justificación breve y verificable. No inventes datos.\n\n"
            + row["prompt"]
        )
        cmd = [args.llama_cli, "-m", str(model), "-p", prompt,
               "-n", str(args.max_new_tokens), "-c", str(args.context_size),
               "-t", str(args.threads),
               "--temp", "0", "--seed", "424242",
               "--no-display-prompt", "--simple-io"]
        # The pinned llama.cpp CLI supports -st; avoid legacy conversation
        # and reasoning switches that are absent from this pinned revision.
        cmd.append("-st")
        code, raw, diagnostics, elapsed = run_cli(cmd, timeout=900)
        safe_raw = sanitize_model_output(raw)
        response_text = extract_response(safe_raw, prompt)
        (out / f"{row['id']}.sanitized.txt").write_text(safe_raw[-12000:], encoding="utf-8")
        (out / f"{row['id']}.stderr.txt").write_text(diagnostics[-12000:], encoding="utf-8")
        outputs.append({
            "id": row["id"], "category": row["category"],
            "prompt": row["prompt"], "output": safe_raw[-12000:],
            "response_text": response_text,
            "exit_code": code, "wall_seconds": elapsed,
            "prefill_tokens_per_second": parse_rate(raw + "\n" + diagnostics, "prompt eval time"),
            "decode_tokens_per_second": parse_rate(raw + "\n" + diagnostics, "eval time"),
            "reference": row["reference"],
            "rubric": row["rubric"],
            "evaluation_status": "awaiting_blind_or_human_scoring" if response_text.strip() else "invalid_empty_or_reasoning_only",
            "reasoning_trace_stored": False,
        })
        if code != 0:
            print(f"WARNING: inference failed for {row['id']}", file=sys.stderr)

    with (out / "responses.jsonl").open("w", encoding="utf-8") as f:
        for row in outputs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def optional_mean(key):
        values = [r[key] for r in outputs if r[key] is not None]
        return round(sum(values) / len(values), 3) if values else None

    def percentile(values, p):
        if not values:
            return None
        ordered = sorted(values)
        index = (len(ordered) - 1) * p
        low = int(index)
        high = min(low + 1, len(ordered) - 1)
        return round(ordered[low] + (ordered[high] - ordered[low]) * (index - low), 3)

    prefill_values = [r["prefill_tokens_per_second"] for r in outputs if r["prefill_tokens_per_second"] is not None]
    decode_values = [r["decode_tokens_per_second"] for r in outputs if r["decode_tokens_per_second"] is not None]
    wall_values = [r["wall_seconds"] for r in outputs if r["exit_code"] == 0]
    summary = {
        "schema_version": 1,
        "status": "completed" if all(r["exit_code"] == 0 and bool(r["response_text"].strip()) for r in outputs) else "partial",
        "run_type": manifest["run_type"],
        "model_sha256": manifest["model_sha256"],
        "threads": args.threads,
        "prompt_count": len(outputs),
        "successful_prompts": sum(r["exit_code"] == 0 and bool(r["response_text"].strip()) for r in outputs),
        "empty_or_reasoning_only_prompts": sum(not bool(r["response_text"].strip()) for r in outputs),
        "peak_child_rss_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 2),
        "llama_bench": [
            {
                "test": r.get("test"), "threads": r.get("n_threads"),
                "prompt_tokens": r.get("n_prompt"), "generation_tokens": r.get("n_gen"),
                "tokens_per_second": r.get("avg_ts"), "stddev_tokens_per_second": r.get("stddev_ts")
            }
            for r in bench_rows
        ],
        "mean_prefill_tokens_per_second": optional_mean("prefill_tokens_per_second"),
        "median_prefill_tokens_per_second": percentile(prefill_values, 0.5),
        "p90_prefill_tokens_per_second": percentile(prefill_values, 0.9),
        "mean_decode_tokens_per_second": optional_mean("decode_tokens_per_second"),
        "median_decode_tokens_per_second": percentile(decode_values, 0.5),
        "p90_decode_tokens_per_second": percentile(decode_values, 0.9),
        "median_prompt_wall_seconds": percentile(wall_values, 0.5),
        "p90_prompt_wall_seconds": percentile(wall_values, 0.9),
        "note": "Sanitized full holdout outputs include evaluator references for offline scoring; references were never sent to the model. Reasoning traces are stripped before artifact writes. No automated quality score is claimed.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "completed":
        raise SystemExit("inference failed or produced no user-facing answer for one or more prompts")

if __name__ == "__main__":
    main()
