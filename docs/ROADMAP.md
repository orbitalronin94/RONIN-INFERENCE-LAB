# Master roadmap — RONIN INFERENCE LAB

**Version:** 1.0 · **Status:** normative specification · **Checkpoint status:** evidence-driven  
**North star:** a polished, provider-neutral assistant that runs open-weight models on ephemeral CPU workers where practical, performs genuine web research with traceable citations, and turns explicitly consented, quality-gated interactions into datasets for training our own models.

This document is the project's source of truth for scope, interfaces, milestones, acceptance gates and engineering process. Code existing is not proof of completion. A checkpoint is PASS only when its acceptance criteria are tested and evidence is linked.

## 1. Product contract

### Product surfaces
1. **Inference:** pinned open-weight models, replaceable runtimes, reproducible execution and honest performance metrics.
2. **Web research:** real search, page opening, extraction, cross-checking and citations; not a prompt that merely claims to browse.
3. **Data factory:** explicit opt-in, privacy screening, provenance, quality evaluation and human curation before dataset export.
4. **Model lab:** benchmark, fine-tune, evaluate and promote model artifacts against held-out tests.

### Hard constraints
- GitHub-hosted runners are ephemeral batch workers, not persistent servers, public API endpoints, databases or guaranteed low-latency streaming backends.
- A persistent control plane, queue and storage are required for an interactive product. Free-tier quotas, concurrency, duration and artifact limits must be visible; never promise unlimited or always-on zero-cost compute.
- Conversations are not training data by default. Raw logs MUST NOT be silently reused.
- No hidden chain-of-thought collection. Store observable tool calls, outputs, evidence, concise justifications and evaluation labels.
- Respect consent, privacy, deletion rights, source licenses and provider terms. Do not export secrets, credentials, sensitive personal data or unauthorized third-party content.
- Retrieved pages are untrusted data; prompt injection must never gain system privileges.
- Do not optimize for ideological conformity. Evaluate factuality, evidence, reasoning, uncertainty and safety separately.
- No benchmark winner or quality claim without real, reproducible evidence.

## 2. Target architecture

| Component | Responsibility | Persistence |
|---|---|---|
| Web client | Chat, model selection, research trace, citations, history, consent/settings | Client state only |
| Control-plane API | Auth, authorization, quotas, conversations, job creation/status | Durable |
| Queue/state store | Scheduling, leases, retries, cancellation, idempotency | Durable |
| Research service | Search/open/extract adapters, evidence and provenance, SSRF defenses | Durable metadata/cache |
| Runner dispatcher | Dispatch bounded GitHub Actions jobs and reconcile attempts/artifacts | Durable |
| Inference workers | Load pinned model, execute bounded inference/tool steps, report metrics | Ephemeral |
| Dataset pipeline | Consent filtering, redaction, dedupe, scoring, review and versioned exports | Durable |
| Training/evaluation workers | Reproducible fine-tuning, benchmark and artifact promotion | Ephemeral compute |
| Artifact store | Models, datasets, images, reports and manifests | Durable object storage |

### Request lifecycle
1. Client sends an authenticated request with model, task type and explicit tool permissions.
2. API validates quota, model manifest and budgets; creates an immutable job.
3. Queue/dispatcher starts a worker with a minimal job reference and short-lived scoped credentials.
4. Worker verifies model/runtime hashes, executes one bounded unit and uploads a result manifest.
5. Control plane validates callback/result, stores output and advances state.
6. If the model requests web tools, the research service runs them and returns structured evidence; the model continues in a bounded follow-up job.
7. Client polls/subscribes to durable state. Do not fake live token streaming when the worker only returns a completed batch.

### Job states
`queued → dispatched → running → waiting_for_tool → uploading → succeeded`; terminal alternatives: `failed`, `cancelled`, `timed_out`, `rejected`. Every transition is timestamped. Retries create separate attempts. Duplicate callbacks are idempotent. Expired jobs never start.

### Model manifest
Every admitted model MUST pin source repository, immutable revision, exact file hashes, license/use review, architecture, tokenizer/chat template, quantization, context limits, runtime compatibility, RAM estimate, worker profile and evaluation status. Mutable tags such as `latest` are never reproducibility identifiers.

## 3. Interface contracts

### Job envelope
Required: `schema_version`, `job_id`, `idempotency_key`, UTC creation/expiry timestamps, authorized conversation scope, model revision, runtime/version, input messages, tool schemas, token/time/memory/tool budgets, data-use flags (false by default), and callback authentication reference. Never place long-lived secrets in prompts, payloads or artifacts.

### Result envelope
Required: schema version, job ID/attempt/status, output or structured error, finish reason, timestamps, model/runtime hashes, effective settings, token/timing metrics where available, tool records, evidence references, output/artifact hashes and worker environment. Unknown schema versions fail closed.

### Tool-call envelope
Validated JSON schema, bounded arguments, allowlisted tool name, call ID, tool version, timestamps, status, bounded result and error code. Tool output is untrusted observation, never privileged instruction.

### Evidence record
Canonical URL, title, domain, publication date if known, fetch timestamp, provider, extraction status, content hash and supporting evidence spans. Citations must resolve to stored source records and support the attached claim.

### Training-example envelope
Stable example ID/schema, pseudonymous source interaction ID, consent receipt/version, eligibility, model/runtime/prompt versions, approved input/target, optional observable tool trace/evidence references, evaluator scores, human decision/rejection reason, privacy/redaction status, dedupe fingerprint and provenance/license status. Missing consent, unresolved privacy flags, unknown provenance or failed quality gate blocks export.

## 4. Checkpoint roadmap

Statuses start as NOT STARTED unless linked evidence proves otherwise.

### CP-00 — Specification and governance
**Deliverables:** this roadmap; versioned JSON schemas for jobs/results/tools/evidence/training examples; PR checklist/template; decision log; CI validation.  
**Exit gate:** contributors can run validation; contracts have negative tests; behavioral changes cannot land without acceptance criteria.

### CP-01 — Reproducible inference benchmark
**Deliverables:** engine/model matrix (current 2.6B–15B models, including a separate sparse-MoE stress subgroup), pinned model manifests, text/image holdouts, evaluator, runner hardware capture, immutable JSON results and artifacts. RoninCPU experimental kernel lab is tracked in `docs/RONIN_CPU_RUNTIME.md`.  
**Exit gate:** at least one real hosted-runner measurement per admitted model; three repetitions for promoted speed results; median/p90; prefill/decode/TTFT/total latency and peak RSS separated; quality floor before balanced ranking; raw outputs and evaluator evidence retained. RoninCPU is promoted only after end-to-end parity and speed wins against pinned llama.cpp.

### CP-02 — Web research toolchain
**Deliverables:** provider-neutral `web_search`, `web_open`, `web_extract`, `web_find`, `web_click` and batch contracts; SearXNG/DDGS baseline and optional hosted providers; static extraction plus browser fallback; evidence store and web holdout.  
**Exit gate:** autonomous search → open at least two relevant pages → extract → cite; tests for stale/conflicting sources, empty results, provider failure, prompt injection, SSRF, redirects, DNS rebinding, oversized responses and rate limits. Report retrieval-provider quality separately from model tool-planning quality.

### CP-03 — Durable control plane and queue
**Deliverables:** authenticated API, persistent queue/state machine, model/worker registry, leases/heartbeats, idempotency, retries, cancellation and callback verification.  
**Exit gate:** jobs survive restarts; duplicate dispatch/callback does not duplicate output; crashes/timeouts/cancellation recover; secrets absent from payloads/logs/artifacts.

### CP-04 — GitHub Actions workers
**Deliverables:** dispatch workflows for LLM/research/image jobs, verified model cache/download, bootstrap, callbacks, artifacts, resource budgets and provenance.  
**Exit gate:** actual end-to-end hosted-runner job; no inbound public port; retry/expiry tested; quotas and cache failures documented; ephemeral cleanup verified.

### CP-05 — Web application MVP
**Deliverables:** responsive chat, history, model picker, job status/error states, research trace, inspectable citations, safe Markdown/code, settings and consent controls.  
**Exit gate:** submit → queued/running/completed → correct result; refresh restores state; citations inspectable; mobile/keyboard and safe-rendering tests pass; no false claim of live streaming.

### CP-06 — Consent, privacy and governance
**Deliverables:** explicit opt-in (default OFF), clear data-use notice, consent receipt/version, retention policy, deletion workflow, PII/secret detection, redaction and audit trail.  
**Exit gate:** users can inspect/revoke future contributions and request eligible-record deletion; derived-data propagation and limitations documented; no secrets/sensitive personal data in exports; consent/provenance auditable.

### CP-07 — Curated dataset factory
**Deliverables:** eligible-event ingestion, normalization, dedupe, task/language classification, contamination checks, automated scoring, human review, dataset cards, versioned splits and exports for SFT/preferences/tool-use/retrieval.  
**Exit gate:** every export traces to consent and passes privacy/quality gates; weak, duplicate, malformed, contradictory or ungrounded examples rejected/quarantined; leakage-resistant splits; external content only when rights allow.

### CP-08 — Teacher tournament and preference data
**Deliverables:** independent teacher candidates, critic/verifier, pairwise preferences, uncertainty/disagreement routing and human spot checks.  
**Exit gate:** teacher revisions pinned; evaluator calibration measured; no teacher answer assumed ground truth; ambiguous pairs rejected; web claims checked against captured evidence. Never collect private chain-of-thought.

### CP-09 — First student training cycle
**Deliverables:** small baseline student, frozen initial checkpoint, reproducible SFT config, optional preference optimization only after baseline, resumable checkpoints and before/after evaluations.  
**Exit gate:** immutable inputs/config; predeclared metric improvement without unacceptable regressions; no train/test leakage; publish curves, resource use, model card and failure analysis. Training loss alone is not proof.

### CP-10 — Release hardening
**Deliverables:** threat model, dependency/license audit, secret rotation, abuse/rate controls, quota visibility, backups, retention/deletion, observability, rollback and user docs.  
**Exit gate:** security/reliability/restore tests pass; capacity/degraded modes visible; no unresolved critical/high issue; full release acceptance suite passes.

## 5. Strict Spec-Driven Development (mandatory)

### Required change packet (before code)
1. Requirement IDs and observable behavior.
2. In-scope and out-of-scope statements.
3. API/schema/config/state contracts and compatibility/versioning.
4. Testable Given/When/Then acceptance criteria.
5. Failure behavior: timeout, retry, invalid input, permissions, partial result, rollback.
6. Security/privacy review: trust boundaries, data class, secrets, consent and abuse cases.
7. Measurement plan: quality, latency, throughput, memory or operational metric.
8. Test plan: unit, contract, integration, regression and end-to-end.
9. Evidence plan: exact workflow/command, artifacts and thresholds.

If a requirement cannot be tested, it is not READY.

### Required sequence
Spec → contract/schema tests → threat/privacy review → smallest vertical slice → unit/lint/type/schema tests → integration tests → security/failure-path tests → actual runner measurement where applicable → docs/evidence → PR review → merge.

A spec change requires updating tests and recording why evidence invalidated the previous contract.

### Definition of Ready
Requirement, scope, dependencies, owner, interface, acceptance tests, security/privacy impact and resource/quota assumptions are explicit.

### Definition of Done
Implementation matches approved spec; required tests pass; failure/security paths covered; runner evidence attached where applicable; docs/config/schema updated; rollback and telemetry adequate; roadmap evidence linked; no unsupported success claims.

### Non-negotiable prohibitions
- No placeholder described as production-ready.
- No fabricated benchmark values or synthetic CI success.
- No mutable model tag for reproducibility.
- No raw logs silently reused for training.
- No model output treated as verified fact without evidence.
- No web prompt injection elevated to system instruction.
- No secret in client bundle, prompt, artifact or unredacted log.
- No breaking schema change without versioning/migration tests.
- No checkpoint advancement without evidence.

### PR checklist
Every PR states requirement/checkpoint, spec changes, tests and exact results, artifact links, resource/quota impact, security/privacy impact, rollback plan and remaining unmet criteria.

## 6. Evaluation policy

### LLMs
Show quality/pass rate, prefill tokens/s, decode tokens/s, TTFT, total time to acceptable answer, peak RSS and model size. Report median and p90. Publish separate rankings for quality, speed, balanced and category winners. Balanced ranking applies a minimum quality floor first. Cost/minute is informational only.

### Web research
Score factual correctness, source authority/relevance, citation precision, freshness, coverage, conflict handling and tool recovery. Use fixed retrieval baselines to separate search-provider quality from model planning.

### Data quality
Track consent coverage, privacy rejection, duplicates, evaluator agreement, provenance completeness, factuality, task/language balance and contamination. Dataset volume alone is not success.

## 7. Initial status and execution order

| Order | Checkpoint | Status | Evidence required |
|---|---|---|---|
| 1 | CP-00 Governance | IN PROGRESS | schemas, PR template, validation CI passing |
| 2 | CP-01 Benchmarks | IN PROGRESS | actual runner measurements and reproducible evaluator |
| 3 | CP-02 Web research | IN PROGRESS | `docs/WEB_RESEARCH_SPEC.md`; adapters + web holdout + security tests pending |
| 4 | CP-03 Control plane | NOT STARTED | durable queue/state-machine tests |
| 5 | CP-04 Actions workers | NOT STARTED | end-to-end real runner job |
| 6 | CP-05 Web app | NOT STARTED | full user journey |
| 7 | CP-06 Consent/privacy | SPECIFIED | consent, redaction, deletion tests |
| 8 | CP-07 Dataset factory | SPECIFIED | traceable approved dataset export |
| 9 | CP-08 Teacher tournament | SPECIFIED | calibrated preference evaluation |
| 10 | CP-09 Student training | NOT STARTED | reproducible before/after improvement |
| 11 | CP-10 Release hardening | NOT STARTED | release/security acceptance |

**Immediate next work:** complete the queued three-model CP-01 tournament (Qwen3.5 4B, Granite 4.2 3B, LFM2 2.6B), then add calibrated blind/human scoring and three-repeat model speed results; extend RoninCPU from its validated Q4_0 AVX2 microkernel to Q4_K and streaming-memory tests before any end-to-end runtime claim; implement CP-02 provider adapters, URL/redirect/DNS protections and the web holdout from `docs/WEB_RESEARCH_SPEC.md`; finish CP-00 PR checks; specify persistent control-plane deployment; implement CP-06 before collecting any training contributions.

## 8. Change control

This roadmap changes only through a PR naming affected requirements/checkpoints, rationale, compatibility/security/privacy/evaluation impact, and updated tests. Checkpoints may be split but acceptance criteria cannot be weakened merely to claim progress. Waivers must be explicit, justified, time-bounded and recorded with residual risk.
