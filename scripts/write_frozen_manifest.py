#!/usr/bin/env python3
"""Write a content-addressed manifest for one frozen benchmark preparation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-revision", default="")
    parser.add_argument("--engine-revision", default="")
    parser.add_argument("--threads", default="4")
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--compiler", default="")
    args = parser.parse_args()

    models = [
        item for path in sorted(args.models_dir.glob("*.gguf"))
        if (item := describe(path)) is not None
    ]
    cache_record = Path(os.getenv("RONIN_CACHE_RECORD", "artifacts/llm-smoke/preparation-cache.txt"))
    cache_status = cache_record.read_text(encoding="utf-8").strip() if cache_record.exists() else None
    cmake_output = subprocess.run(["cmake", "--version"], text=True, capture_output=True, check=False).stdout.splitlines()
    manifest = {
        "manifest_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": args.source_revision,
        "engine": {
            "repository": "https://github.com/ggml-org/llama.cpp",
            "revision": args.engine_revision,
            "binary": describe(args.binary),
        },
        "build": {
            "compiler": args.compiler,
            "cmake": cmake_output[0] if cmake_output else None,
            "cache": cache_status,
        },
        "runner": {
            "os": platform.platform(),
            "architecture": platform.machine(),
            "cpu": platform.processor() or os.getenv("RONIN_CPU_MODEL", ""),
            "cpu_model": os.getenv("RONIN_CPU_MODEL"),
            "cpu_isa_hash": os.getenv("RONIN_CPU_ISA_HASH"),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "threads": int(args.threads),
        "holdout": describe(args.holdout),
        "models": models,
        "model_count": len(models),
        "integrity": "sha256",
        "reuse_policy": "immutable within this workflow run; model cache persistence is not assumed",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Frozen manifest: {args.output} ({len(models)} GGUF files hashed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
