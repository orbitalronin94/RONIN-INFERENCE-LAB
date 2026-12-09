#!/usr/bin/env python3
"""Validate holdout structure without exposing reference answers in CI logs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_jsonl(path):
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}")
    return rows

text_rows = load_jsonl(ROOT / "benchmarks/text-holdout-50.jsonl")
image_rows = load_jsonl(ROOT / "benchmarks/image-holdout-24.jsonl")
web_rows = load_jsonl(ROOT / "benchmarks/web-research-holdout-30.jsonl")

assert len(text_rows) == 50, f"expected 50 text items, got {len(text_rows)}"
assert len(image_rows) == 24, f"expected 24 image items, got {len(image_rows)}"
assert len(web_rows) == 30, f"expected 30 web research items, got {len(web_rows)}"
assert len({r["id"] for r in text_rows}) == 50, "duplicate text IDs"
assert len({r["id"] for r in image_rows}) == 24, "duplicate image IDs"
assert len({r["id"] for r in web_rows}) == 30, "duplicate web research IDs"

for row in text_rows:
    for key in ("id", "category", "prompt", "reference", "rubric"):
        assert row.get(key), f"text item {row.get('id')} missing {key}"

for row in image_rows:
    for key in ("id", "category", "prompt", "seed", "width", "height"):
        assert key in row, f"image item {row.get('id')} missing {key}"
    assert row["width"] > 0 and row["height"] > 0

for row in web_rows:
    for key in ("id", "category", "prompt", "rubric"):
        assert row.get(key), f"web item {row.get('id')} missing {key}"

categories = {}
for row in text_rows:
    categories[row["category"]] = categories.get(row["category"], 0) + 1
print(f"OK: {len(text_rows)} text items; category counts={categories}")
print(f"OK: {len(image_rows)} image prompts; unique IDs and fixed seeds")
print(f"OK: {len(web_rows)} web research tasks; unique IDs and evaluator-only rubrics")
print("Reference answers and rubrics were not printed.")
