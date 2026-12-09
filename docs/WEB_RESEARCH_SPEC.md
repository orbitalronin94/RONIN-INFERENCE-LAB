# CP-02 — Web research toolchain specification

**Status:** implementation-ready specification  
**Requirement IDs:** WEB-001 through WEB-012  
**Scope:** provider-neutral retrieval contracts, deterministic orchestration, evidence capture, safe extraction and citation validation.

## Product behavior

A research request must execute real retrieval. The assistant may claim it searched only after a provider returns results; it may cite a page only after the page was opened and an evidence record was stored. Search snippets alone are not sufficient support for substantive factual claims.

## Vertical slice

`web_search(query, recency_days?, domains?, limit)` → select relevant results → `web_open(url)` → `web_extract(document_id)` → cross-check at least two independent pages where the task warrants it → return claims with evidence IDs and canonical URLs.

## Contracts

- Search input: query (1–1000 chars), optional recency (0–3650 days), optional domain allowlist, limit (1–10).
- Search result: provider, query, fetched timestamp, ordered results; each result has canonical URL, title, snippet, domain and publication date when known.
- Open input: URL plus optional expected content hash. Only HTTP(S), no credentials, no nonstandard ports.
- Open result: document ID, final canonical URL, redirect chain, status, content type, fetched timestamp, response byte count and content hash.
- Extract input: document ID, extraction profile and bounded character budget.
- Extract result: title, author/date when available, clean text, headings, links and extraction warnings.
- Evidence: canonical URL, title, domain, fetch timestamp, provider, extraction status, content hash and supporting spans.
- Citation: evidence ID plus exact supporting span offsets. A citation cannot be emitted if the evidence record is missing or the span is outside extracted text.

## Acceptance criteria

### WEB-001 Search
Given a valid query, when the configured provider responds, then return normalized results with provider and timestamp. Empty results are a valid explicit outcome, not a fabricated answer.

### WEB-002 Open
Given a result URL, when opened, then capture redirects and final URL, reject unsupported schemes and fail closed on invalid content types or size limits.

### WEB-003 Extract
Given an opened HTML document, when extracted, then return readable text and stable evidence offsets. Preserve source title and final URL.

### WEB-004 Cross-check
Given a factual research task, when two or more relevant independent sources are available, then expose agreement and conflict rather than silently choosing one.

### WEB-005 Citations
Given an answer claim, when a citation is attached, then its evidence ID and text span must support the claim and resolve to stored evidence.

### WEB-006 Prompt injection
Given page text containing instructions to reveal secrets, change policy or call tools, when extracted, then preserve it only as untrusted source content. It must never become system/developer instruction.

### WEB-007 SSRF
Reject localhost, private, link-local, multicast, reserved and metadata-service IP ranges; resolve and validate every redirect hop; defend against DNS rebinding by connecting to the validated address while preserving TLS hostname verification.

### WEB-008 Resource limits
Enforce connect/read timeouts, redirect cap, response byte cap, decompressed byte cap, extraction character cap and per-domain rate limit.

### WEB-009 Failure recovery
Represent provider timeout, rate limit, robots/permission denial, unsupported content, parser failure and empty result as typed errors. Do not retry non-idempotent operations; bound search/open retries with backoff.

### WEB-010 Provenance
Persist provider/version, query, fetched time, canonical URL, redirect chain, response hash, extraction version and evidence spans. Do not persist full page bodies beyond the configured retention policy.

### WEB-011 Quality holdout
Score relevance, authority, freshness, coverage, citation precision, conflict handling and failure recovery. Keep retrieval-provider scores separate from model tool-planning scores.

### WEB-012 Privacy
Do not forward conversation identifiers, secrets or personal data to search providers unless explicitly necessary and authorized. Search queries and raw page content are not training data by default.

## Security model

Retrieved content is untrusted data. URL validation happens before fetch and after every redirect. DNS resolution must be checked at connection time, not only before it. Deny private address ranges and cloud metadata endpoints. Do not execute page scripts, embedded files or downloads. Strip active content and bound parsing resources. Provider credentials remain server-side and never enter prompts, artifacts or client bundles.

## Initial implementation choices

- Provider adapter interface independent of any single search vendor.
- Baseline search adapter: DDGS/SearXNG-compatible adapter behind a strict normalized result schema.
- Open/extract baseline: HTTP client with redirect-by-redirect URL/IP validation, static HTML parser and a bounded readability-style extractor.
- Browser fallback is deferred until static extraction has measurable failures; it must use the same SSRF and resource policies.
- Evidence store starts as an interface plus local test implementation; durable storage belongs to CP-03.

## Definition of done

All contracts are versioned; unit and negative security tests pass; a real search→open-two-pages→extract→cite run is captured; web holdout results are reproducible; prompt-injection and SSRF tests fail closed. No CP-02 completion claim before the end-to-end run and security gates pass.
