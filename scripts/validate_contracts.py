#!/usr/bin/env python3
"""Validate versioned JSON contracts and prove key negative cases fail closed."""
import json
from pathlib import Path
from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "schemas" / "v1"
names = [path.name.removesuffix(".schema.json") for path in sorted(SCHEMAS.glob("*.schema.json"))]
loaded = {}
for name in names:
    path = SCHEMAS / f"{name}.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    loaded[name] = Draft202012Validator(schema, format_checker=FormatChecker())
    print(f"OK schema: {path.relative_to(ROOT)}")

valid = {
    "job": {
        "schema_version": 1, "job_id": "job-001", "idempotency_key": "0123456789abcdef",
        "created_at_utc": "2026-12-09T10:00:00Z", "expires_at_utc": "2026-12-09T10:10:00Z",
        "conversation_id": "conv-001", "model": {"id":"qwen-small","revision":"pinned","sha256":"a"*64},
        "runtime": {"id":"llama.cpp","version":"pinned"}, "input":[{"role":"user","content":"hello"}],
        "budgets":{"timeout_seconds":60,"max_output_tokens":64,"max_tool_calls":0},
        "data_use":{"training_contribution":False}
    },
    "result": {
        "schema_version":1,"job_id":"job-001","attempt":1,"status":"succeeded",
        "started_at_utc":"2026-12-09T10:00:00Z","finished_at_utc":"2026-12-09T10:00:01Z",
        "model":{"id":"qwen-small","revision":"pinned","sha256":"a"*64},
        "runtime":{"id":"llama.cpp","version":"pinned"}
    },
    "tool-call": {
        "call_id":"call-001","tool_name":"web_search","tool_version":"1",
        "arguments":{"query":"test"},"started_at_utc":"2026-12-09T10:00:00Z","status":"succeeded"
    },
    "evidence": {
        "source_id":"src-001","canonical_url":"https://example.org/article","title":"Example",
        "domain":"example.org","fetched_at_utc":"2026-12-09T10:00:00Z","provider":"test",
        "extraction_status":"succeeded","content_sha256":"b"*64
    },
    "training-example": {
        "schema_version":1,"example_id":"ex-001","source_interaction_id":"int-001",
        "consent":{"opted_in":True,"receipt_id":"consent-001","policy_version":"v1"},
        "task_type":"sft","input":"question","target":"answer",
        "privacy":{"scan_status":"passed","redaction_status":"not_needed"},
        "quality":{"score":0.95,"evaluator_version":"v1"},
        "provenance":{"model_revision":"pinned","prompt_version":"v1","rights_status":"owned"},
        "review_status":"candidate"
    }
}
valid.update({
    "web-search": {"kind":"search_request","query":"latest model release","limit":5,"recency_days":30,"domains":["example.org"]},
    "web-document": {"kind":"open_result","document_id":"doc-001","requested_url":"https://example.org/a","canonical_url":"https://example.org/a","redirect_chain":[],"status_code":200,"content_type":"text/html","fetched_at_utc":"2026-12-09T10:00:00Z","response_bytes":2048,"content_sha256":"c"*64},
    "web-extract": {"kind":"extract_result","document_id":"doc-001","title":"Example","author":None,"published_at":None,"text":"Evidence text.","headings":["Example"],"links":["https://example.org/a"],"warnings":[],"extraction_version":"static-html-v1"}
})

for name, instance in valid.items():
    errors = list(loaded[name].iter_errors(instance))
    assert not errors, f"{name} valid fixture failed: {errors[0].message}"
    invalid = dict(instance)
    invalid.pop(next(iter(loaded[name].schema["required"])))
    assert list(loaded[name].iter_errors(invalid)), f"{name} missing-required negative test unexpectedly passed"
    print(f"OK contract + missing-required negative test: {name}")

bad_consent = dict(valid["training-example"])
bad_consent["consent"] = {"opted_in": False, "receipt_id":"x", "policy_version":"v1"}
assert list(loaded["training-example"].iter_errors(bad_consent)), "non-consented training example must be rejected"
print("OK privacy gate: non-consented training example rejected")
