#!/usr/bin/env python3
"""Run a persistent llama-server process against a complete prompt holdout.

The model is loaded once per run. Responses are streamed so TTFT is measured
from request start to the first user-visible content chunk. Private reasoning
fields are ignored and never written to artifacts.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 3)


def median(values):
    return percentile(values, 0.5)


def choose_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def http_json(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_ready(process, base_url, timeout, log_path):
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        if process.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-6000:]
            raise RuntimeError(f"llama-server exited with {process.returncode}\n{tail}")
        try:
            result = http_json(base_url + "/health", timeout=3)
            if result.get("status") == "ok":
                return time.perf_counter() - started
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass
        time.sleep(1)
    raise TimeoutError(f"llama-server did not become ready within {timeout}s")


def sanitize(text):
    """Strip known reasoning wrappers; do not capture separate reasoning fields."""
    value = text
    for opening, closing in (
        ("[Start thinking]", "[End thinking]"),
        ("<think>", "</think>"),
        ("<|thinking|>", "<|/thinking|>"),
    ):
        if opening in value:
            before, after = value.split(opening, 1)
            value = before + after.split(closing, 1)[1] if closing in after else before
    lower = value.lower()
    if "thinking process:" in lower:
        value = value[:lower.index("thinking process:")]
    return value.strip()


def stream_chat(base_url, messages, max_tokens, seed, timeout):
    payload = {
        "model": "ronin-local",
        "messages": messages,
        "temperature": 0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": True,
    }
    request = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_content = None
    content = []
    timings = None
    usage = None
    finish_reason = None
    try:
        response_context = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        body = error.read(4000).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from chat endpoint: {body}") from error
    with response_context as response:
        while True:
            line = response.readline()
            if not line:
                break
            line = line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(chunk.get("timings"), dict):
                timings = chunk["timings"]
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            for choice in choices:
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                # Accept OpenAI-compatible delta and non-stream message shapes.
                piece = delta.get("content")
                if piece is None:
                    piece = (choice.get("message") or {}).get("content")
                if isinstance(piece, list):
                    piece = "".join(
                        item.get("text", "") for item in piece
                        if isinstance(item, dict) and item.get("type") == "text"
                    )
                if isinstance(piece, str) and piece:
                    if first_content is None:
                        first_content = time.perf_counter() - started
                    content.append(piece)
    wall = time.perf_counter() - started
    text = sanitize("".join(content))
    return {
        "text": text,
        "ttft_seconds": round(first_content, 6) if first_content is not None else None,
        "wall_seconds": round(wall, 6),
        "timings": timings,
        "usage": usage,
        "finish_reason": finish_reason,
    }


def run_bench(bench, model, threads, output, prompt_tokens=512, generation_tokens=128, repetitions=3):
    command = [
        bench, "-m", str(model), "-p", str(prompt_tokens), "-n", str(generation_tokens),
        "-t", str(threads), "-r", str(repetitions), "-o", "json",
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, timeout=3600,
    )
    (output / "llama-bench.raw.txt").write_text(completed.stdout, encoding="utf-8")
    (output / "llama-bench.exit-code.txt").write_text(str(completed.returncode) + "\n")
    rows = []
    try:
        start_json, end_json = completed.stdout.find("["), completed.stdout.rfind("]")
        if start_json >= 0 and end_json > start_json:
            parsed = json.loads(completed.stdout[start_json:end_json + 1])
            if isinstance(parsed, list):
                rows = parsed
    except json.JSONDecodeError:
        pass
    (output / "llama-bench.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    has_prefill = any(int(row.get("n_prompt", 0) or 0) == prompt_tokens and float(row.get("avg_ts", 0) or 0) > 0 for row in rows)
    has_decode = any(int(row.get("n_gen", 0) or 0) == generation_tokens and float(row.get("avg_ts", 0) or 0) > 0 for row in rows)
    if not (has_prefill and has_decode):
        raise RuntimeError(f"llama-bench did not produce both expected JSON cases (exit {completed.returncode}); see raw artifact")
    if completed.returncode:
        warning = f"llama-bench emitted complete prefill/decode JSON but exited {completed.returncode}; metrics retained, process warning recorded"
        (output / "llama-bench.warning.txt").write_text(warning + "\n", encoding="utf-8")
    return rows, time.perf_counter() - started

def build_server_command(server, model, port, threads, threads_batch, context_size):
    """Use only options supported by both pinned llama.cpp-family servers."""
    base = [
        str(server), "-m", str(model),
        "--host", "127.0.0.1", "--port", str(port),
        "-t", str(threads), "-tb", str(threads_batch),
        "--ctx-size", str(context_size), "--parallel", "1",
        "--alias", "ronin-local", "--metrics",
    ]
    try:
        help_result = subprocess.run(
            [str(server), "--help"], text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=30, check=False,
        )
        help_text = help_result.stdout or ""
    except (OSError, subprocess.TimeoutExpired):
        # Unit tests may supply a non-existent fake executable. Keep the
        # upstream-compatible defaults; real runners inspect the binary help.
        help_text = "--reasoning --reasoning-format"
    if "--reasoning" in help_text:
        base.extend(["--reasoning", "off"])
    if "--reasoning-format" in help_text:
        base.extend(["--reasoning-format", "deepseek"])
    return base

def rate_from_timings(timings, rate_key, count_key, ms_key):
    if not isinstance(timings, dict):
        return None
    value = timings.get(rate_key)
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    count, milliseconds = timings.get(count_key), timings.get(ms_key)
    if isinstance(count, (int, float)) and isinstance(milliseconds, (int, float)) and milliseconds > 0:
        return float(count) * 1000.0 / float(milliseconds)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--llama-server", required=True)
    parser.add_argument("--llama-bench", default=None)
    parser.add_argument("--skip-llama-bench", action="store_true", help="Run only the complete-model holdout; do not invoke llama-bench")
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--threads-batch", type=int, default=None, help="Batch/prefill CPU threads; defaults to --threads")
    parser.add_argument("--context-size", type=int, default=2048)
    parser.add_argument("--max-items", type=int, default=0, help="0 runs the complete holdout")
    parser.add_argument("--warmup-items", type=int, default=0, help="Run the first N holdout prompts after model load, then measure the complete selected holdout")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--bench-prompt-tokens", type=int, default=512)
    parser.add_argument("--bench-generation-tokens", type=int, default=128)
    parser.add_argument("--bench-repetitions", type=int, default=3)
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--request-timeout", type=int, default=1200)
    parser.add_argument("--output", default="artifacts/llm-server")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model = Path(args.model)
    if not model.is_file():
        raise SystemExit(f"model file missing: {model}")
    if (args.threads < 1 or (args.threads_batch is not None and args.threads_batch < 1) or args.context_size < 128 or args.max_new_tokens < 1
            or args.bench_prompt_tokens < 1 or args.bench_generation_tokens < 1
            or args.bench_repetitions < 1):
        raise SystemExit("threads, context-size, token counts and repetitions must be positive and valid")

    rows = [
        json.loads(line)
        for line in Path(args.holdout).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_items < 0:
        raise SystemExit("--max-items must be >= 0")
    if args.warmup_items < 0 or args.warmup_items > len(rows):
        raise SystemExit("--warmup-items must be between 0 and the holdout size")
    if args.max_items == 0:
        selected = rows
    else:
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
        "threads_batch": args.threads_batch if args.threads_batch is not None else args.threads,
        "engine": os.getenv("RONIN_ENGINE_ID", "llama.cpp"),
        "engine_revision": os.getenv("RONIN_ENGINE_COMMIT", "unknown"),
        "model_repo": os.getenv("RONIN_MODEL_REPO", "unknown"),
        "model_revision": os.getenv("RONIN_MODEL_REVISION", "unknown"),
        "model_quantization": os.getenv("RONIN_MODEL_QUANT", "unknown"),
        "model_license": os.getenv("RONIN_MODEL_LICENSE", "unknown"),
        "model_file": str(model),
        "model_bytes": model.stat().st_size,
        "model_sha256": sha256(model),
        "items": [row["id"] for row in selected],
        "warmup_items_requested": args.warmup_items,
        "max_new_tokens": args.max_new_tokens,
        "context_size": args.context_size,
        "llama_bench_config": None if args.skip_llama_bench else {
            "prompt_tokens": args.bench_prompt_tokens,
            "generation_tokens": args.bench_generation_tokens,
            "repetitions": args.bench_repetitions,
        },
        "performance_gate": "full_model_only" if args.skip_llama_bench else "full_model_plus_llama_bench_diagnostic",
        "temperature": 0,
        "seed": 424242,
        "model_loads_per_prompt": 0,
        "reasoning_mode": "off",
        "reasoning_format": "deepseek (separate, not persisted)",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    bench_rows, bench_seconds, bench_error = [], None, None
    if not args.skip_llama_bench:
        if not args.llama_bench:
            parser.error("--llama-bench is required unless --skip-llama-bench is set")
        try:
            bench_rows, bench_seconds = run_bench(
                args.llama_bench, model, args.threads, output,
                args.bench_prompt_tokens, args.bench_generation_tokens, args.bench_repetitions,
            )
        except Exception as error:
            bench_error = f"{type(error).__name__}: {error}"[:2000]
            (output / "llama-bench.error.txt").write_text(bench_error + "\n", encoding="utf-8")
    manifest["llama_bench_wall_seconds"] = round(bench_seconds, 3) if bench_seconds is not None else None

    port = choose_port()
    base_url = f"http://127.0.0.1:{port}"
    server_command = build_server_command(
        args.llama_server, model, port, args.threads,
        args.threads_batch if args.threads_batch is not None else args.threads,
        args.context_size
    )
    (output / "server-command.json").write_text(json.dumps(server_command, indent=2) + "\n")
    server_log = output / "llama-server.log"
    responses = []
    with server_log.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            server_command, stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        try:
            startup_seconds = wait_ready(process, base_url, args.startup_timeout, server_log)
            manifest["server_startup_seconds"] = round(startup_seconds, 3)
            warmup_started = time.perf_counter()
            warmup_records = []
            for warmup_row in rows[:args.warmup_items]:
                warmup_messages = [
                    {
                        "role": "system",
                        "content": (
                            "Responde en español con la solución final directamente. "
                            "No incluyas razonamiento interno ni pasos privados. "
                            "Ofrece solo una justificación breve y verificable. No inventes datos."
                        ),
                    },
                    {"role": "user", "content": warmup_row["prompt"]},
                ]
                warmup_result = stream_chat(
                    base_url, warmup_messages, args.max_new_tokens, 424242, args.request_timeout
                )
                if not warmup_result["text"]:
                    raise RuntimeError(f"warmup prompt {warmup_row['id']} returned empty content")
                warmup_records.append({
                    "id": warmup_row["id"],
                    "wall_seconds": warmup_result["wall_seconds"],
                })
            manifest["warmup_seconds"] = round(time.perf_counter() - warmup_started, 3)
            manifest["warmup_items_completed"] = len(warmup_records)
            manifest["warmup_records"] = warmup_records
            for row in selected:
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "Responde en español con la solución final directamente. "
                            "No incluyas razonamiento interno ni pasos privados. "
                            "Ofrece solo una justificación breve y verificable. No inventes datos."
                        ),
                    },
                    {"role": "user", "content": row["prompt"]},
                ]
                result = {
                    "id": row["id"],
                    "category": row["category"],
                    "prompt": row["prompt"],
                    "exit_code": 0,
                    "reference": row["reference"],
                    "rubric": row["rubric"],
                    "reasoning_trace_stored": False,
                }
                try:
                    last_error = None
                    generated = None
                    # Retry transient per-request failures without restarting or reloading
                    # the resident model. Record attempts so retries remain visible.
                    for attempt in range(1, 4):
                        try:
                            generated = stream_chat(
                                base_url, messages, args.max_new_tokens, 424242, args.request_timeout
                            )
                            if generated["text"]:
                                break
                            raise RuntimeError("empty user-facing content in streamed response")
                        except Exception as error:
                            last_error = error
                            if attempt < 3:
                                time.sleep(attempt * 1.5)
                    if generated is None or not generated["text"]:
                        raise RuntimeError(f"request failed after 3 attempts: {type(last_error).__name__}: {last_error}")
                    result["request_attempts"] = attempt
                    timings = generated["timings"]
                    answer = generated["text"]
                    result.update({
                        "response_text": answer,
                        "output": answer[-12000:],
                        "ttft_seconds": generated["ttft_seconds"],
                        "wall_seconds": generated["wall_seconds"],
                        "prefill_tokens_per_second": rate_from_timings(
                            timings, "prompt_per_second", "prompt_n", "prompt_ms"
                        ),
                        "decode_tokens_per_second": rate_from_timings(
                            timings, "predicted_per_second", "predicted_n", "predicted_ms"
                        ),
                        "server_timings": timings,
                        "usage": generated["usage"],
                        "finish_reason": generated["finish_reason"],
                        "evaluation_status": (
                            "awaiting_blind_or_human_scoring" if answer
                            else "invalid_empty_or_reasoning_only"
                        ),
                    })
                    (output / f"{row['id']}.sanitized.txt").write_text(answer[-12000:], encoding="utf-8")
                except Exception as error:
                    result.update({
                        "response_text": "",
                        "output": "",
                        "exit_code": 1,
                        "error": f"{type(error).__name__}: {error}"[:2000],
                        "evaluation_status": "request_failed",
                        "ttft_seconds": None,
                        "wall_seconds": None,
                        "prefill_tokens_per_second": None,
                        "decode_tokens_per_second": None,
                    })
                    (output / f"{row['id']}.error.txt").write_text(result["error"], encoding="utf-8")
                responses.append(result)
                print(json.dumps({
                    "id": row["id"], "exit_code": result["exit_code"],
                    "ttft_seconds": result.get("ttft_seconds"),
                    "decode_tokens_per_second": result.get("decode_tokens_per_second"),
                }), flush=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)

    manifest["server_startup_seconds"] = manifest.get("server_startup_seconds")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    with (output / "responses.jsonl").open("w", encoding="utf-8") as stream:
        for row in responses:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def values(key):
        return [r[key] for r in responses if isinstance(r.get(key), (int, float))]

    successful = sum(r["exit_code"] == 0 and bool(r.get("response_text", "").strip()) for r in responses)
    summary = {
        "schema_version": 1,
        "status": "completed" if successful == len(responses) else "partial",
        "run_type": manifest["run_type"],
        "model_sha256": manifest["model_sha256"],
        "threads": args.threads,
        "threads_batch": args.threads_batch if args.threads_batch is not None else args.threads,
        "prompt_count": len(responses),
        "successful_prompts": successful,
        "failed_prompts": len(responses) - successful,
        "length_truncated_prompts": sum(r.get("finish_reason") == "length" for r in responses),
        "peak_child_rss_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 2),
        "server_startup_seconds": manifest.get("server_startup_seconds"),
        "llama_bench_wall_seconds": round(bench_seconds, 3) if bench_seconds is not None else None,
        "llama_bench_exit_code": int((output / "llama-bench.exit-code.txt").read_text().strip()) if (output / "llama-bench.exit-code.txt").exists() else None,
        "llama_bench_error": bench_error,
        "llama_bench_warning": (output / "llama-bench.warning.txt").read_text(encoding="utf-8").strip() if (output / "llama-bench.warning.txt").exists() else None,
        "llama_bench": None if args.skip_llama_bench else [
            {
                "test": row.get("test"), "threads": row.get("n_threads"),
                "prompt_tokens": row.get("n_prompt"), "generation_tokens": row.get("n_gen"),
                "tokens_per_second": row.get("avg_ts"),
                "stddev_tokens_per_second": row.get("stddev_ts"),
            }
            for row in bench_rows
        ],
        "median_ttft_seconds": median(values("ttft_seconds")),
        "p90_ttft_seconds": percentile(values("ttft_seconds"), 0.9),
        "median_wall_seconds": median(values("wall_seconds")),
        "p90_wall_seconds": percentile(values("wall_seconds"), 0.9),
        "median_prefill_tokens_per_second": median(values("prefill_tokens_per_second")),
        "p90_prefill_tokens_per_second": percentile(values("prefill_tokens_per_second"), 0.9),
        "median_decode_tokens_per_second": median(values("decode_tokens_per_second")),
        "p90_decode_tokens_per_second": percentile(values("decode_tokens_per_second"), 0.9),
        "note": (
            "The model stays loaded for the entire prompt holdout; it is not reloaded per prompt. "
            "TTFT is measured from request start to first non-empty streamed content. "
            "Server timing fields are null when the pinned server does not emit them. "
            "No automated quality score is claimed; responses require blind/human scoring."
        ),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "completed":
        raise SystemExit("one or more model requests failed or returned empty user-facing content")


if __name__ == "__main__":
    main()
