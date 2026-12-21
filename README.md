# RuleGuard KG

Closed-loop P&C Homeowners (HO-3) AI combining **Change-Time AI SDLC Regulatory Governance (Loop A)** and **Run-Time Claims FNOL-to-Settlement Guardrails (Loop B)** — engineered to run locally at **$0 cost** using Python standard library while mirroring enterprise production contracts.

Built for the **Flarre AI Inc Hackathon 2026** by **Sunil Jadaun**.

## Architecture Overview

**Loop A — Change-Time (AI SDLC & Regulatory Drift)**
- Regulatory Circular (`TX-DOI-2026-07`) + Legacy KG Triples
- Layer 1: Deterministic SHACL Ontology Validator (domain/range + temporal DAG)
- Layer 2: Stable-Beta Build-Time Gate (`TransEBeta` $\mu$-pruning, $\tau = 0.5$)
- Declarative DMN Decision Table Diff (`rules_dmn.json`: `v1 -> v2`)
- Shadow / Canary Rollout Gate (auto-halts on unintended divergence > 0%)

**Loop B — Run-Time (Live Claims FNOL-to-Settlement)**
- Raw FNOL Claim -> Ingress Gate (PII Redaction + Prompt-Injection Quarantine)
- TimelyRAG Effective-Date Filter (`date_of_loss` lock)
- Layer 3: Two-Stage Clause Retrieval (Bi-Encoder -> `BAAI/bge-reranker-v2-m3` hook)
- Declarative DMN Rule Engine (`FIRST`-hit payout math + unit scaling)
- NAIC Model 902 Citation Validator (blocks phantom ISO forms)
- Human-Governed Abstention (adverse denials / OOS backdates)
- Tamper-Evident WORM Audit Ledger (SHA-256 hash chain + OTel spans)

### Why 3 Layers Instead of Pure RAG?
1. **Layer 1 — SHACL (`kg_engine.py`)**: Deterministically catches schema/type mismatches and version-inversion cycles (`HO_04_95_v1 -> supersedes -> HO_04_95_v2`) with zero false positives.
2. **Layer 2 — Stable-Beta (`kg_engine.py`)**: Grounded in `github.com/sukhraj01/stable-beta` — uses the Beta reliability mean $\mu = \alpha/(\alpha+\beta)$ strictly at **build time** (never as an inference reranker) to prune schema-valid but structurally corrupted edges like `(HO_03_51, covers_with_sublimit, sewer_drain_backup)`.
3. **Layer 3 — Cross-Encoder (`kg_engine.py`)**: Closes Stable-Beta's adversarial geometry boundary on subtle legal opposites (`"water backup covered"` vs. `"surface water flood remains EXCLUDED"`), with a configurable `BAAI/bge-reranker-v2-m3` hook and offline local fallback.

## Verified Local Benchmarks (Windows CPU, $0 Cost)

| Suite / Command | Key Result |
| :--- | :--- |
| `py kg_engine.py` | SHACL: **17 checked, 3 violations caught**; Stable-Beta: **12 clean retained, 4/4 structural noise pruned, 1 conflict flagged** (`mu_clean = 0.9832`, `mu_noisy = 0.0225`, `Delta-mu = 0.9608`); Cross-Encoder lifts `HO 04 95 01 25` **`#2 -> #1`** |
| `py test_suite.py` | **8/8 edge-case assertions PASS** (`P50 = 0.273 ms`, `P95 = 0.315 ms`, `P99 = 0.545 ms`) |
| `py governance_ops.py` | PII scrubbed (`SSN`, `EMAIL`, `PHONE`, `POLICY_ACCOUNT`); prompt injection quarantined; SHA-256 WORM ledger intact (**7 entries**, tamper at `#0` caught); shadow canary fired `AUTO_HALT_ROLLBACK` on **2 unintended diffs** |
| `py scale_engine.py` | 1,000 CAT-storm events: **1,645.7 events/sec**, 100 dupes blocked, **0 duplicate payouts**, 32/32 DLQ replayed (100%) |
| `py production_scale_sim.py` | 2,000 multi-tenant events: **3,675.3 events/sec** (`P50 = 0.276 ms`, `P95 = 0.344 ms`), 200/200 dupes blocked, 60/60 Alpha DLQ replayed, **0% Beta noisy-neighbor impact**; Loop A **10,000-policy batch** in **0.098s** (**102,351.7 policies/sec**, 4,000 updated, **0 unintended regressions**, `$12,800,000.00` portfolio delta) |

## Repository Structure

| File | Responsibility |
| :--- | :--- |
| `policy_data.py` | Whole-provision HO-3 clauses (`v1`/`v2`), 17 labeled KG triples, 5 edge-case test claims |
| `kg_engine.py` | SHACL validator, Stable-Beta build-time $\mu$-gate, TimelyRAG date filter, 2026 `BAAI/bge-reranker-v2-m3` hook |
| `rules_dmn.json` | Declarative DMN decision tables (`FIRST` hit policy) separated from Python code |
| `mcp_rules.py` | Loop A SDLC regression diff + Loop B deterministic DMN engine & NAIC Model 902 citation blocker |
| `governance_ops.py` | PII/prompt-injection ingress gate, SHA-256 WORM audit ledger + OTel spans, shadow/canary rollout |
| `app.py` | Zero-dependency interactive local web dashboard (`http://127.0.0.1:8000`) |
| `test_suite.py` | 8 end-to-end assertions + 500-claim latency benchmark |
| `scale_engine.py` | 1,000-event CAT-storm resilience benchmark (idempotency, circuit breaker, DLQ replay) |
| `production_scale_sim.py` | 2,000-event multi-tenant isolation + KEDA autoscale trace + 10,000-policy Loop A batch |
| `Dockerfile` | Fail-fast container running `test_suite.py && governance_ops.py` at build time |
| `deploy/docker-compose.yml` | Local multi-service topology reference (Redis, workers, API) |
| `deploy/k8s_keda_autoscaler.yaml` | Queue-lag KEDA autoscaling manifest for CAT-storm spikes |

## Quick Start

No paid APIs or heavy packages required (Python 3.10+). On Windows use `py` (on Linux/macOS use `python3`):

- `py test_suite.py` — 8/8 edge-case assertions + latency benchmark
- `py governance_ops.py` — PII gate, prompt-injection quarantine, WORM hash chain, shadow canary
- `py kg_engine.py` — SHACL + Stable-Beta + 2-stage retrieval checks
- `py scale_engine.py` — 1,000-event CAT-storm resilience test
- `py production_scale_sim.py` — 2,000-event multi-tenant + 10,000-policy Loop A batch
- `py app.py` — launch interactive dashboard at `http://127.0.0.1:8000`
- Docker build/run: `docker build -t ruleguard-kg . && docker run -p 8000:8000 ruleguard-kg`

## Enterprise Production Path (Documented, Not Over-Built Locally)
- **Durable Multi-Day Workflows**: `Temporal.io` for claims paused awaiting adjuster photos/estimates.
- **Data Stores**: `Neo4j` / `Amazon Neptune` for versioned KG + `pgvector` / `Qdrant` sharded by `tenant_id`.
- **Security & Observability**: mTLS (`SPIFFE/SPIRE`), cloud KMS tenant keys, Prometheus `/metrics` + Grafana alerts for DLQ depth and $\Delta\mu$ drift.