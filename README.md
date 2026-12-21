# RuleGuard KG

Closed-loop P&C Homeowners (HO-3) AI combining **Change-Time AI SDLC Regulatory Governance (Loop A)** and **Run-Time Claims FNOL-to-Settlement Guardrails (Loop B)** — engineered to run locally at **$0 cost** using Python standard library while mirroring enterprise production contracts.

Built for the **Flarre AI Inc Hackathon 2026** by **Sunil Jadaun**.

---

## Architecture Overview

```text
LOOP A — CHANGE-TIME (AI SDLC & Regulatory Drift)
  Regulatory Circular (TX-DOI-2026-07) + Legacy KG Triples
     -> Layer 1: Deterministic SHACL Ontology Validator (domain/range + temporal DAG)
     -> Layer 2: Stable-Beta Build-Time Gate (TransEBeta mu-pruning, tau = 0.5)
     -> Declarative DMN Decision Table Diff (rules_dmn.json: v1 -> v2)
     -> Shadow / Canary Rollout Gate (auto-halts on unintended divergence > 0%)

LOOP B — RUN-TIME (Live Claims FNOL-to-Settlement)
  Raw FNOL Claim
     -> Ingress Gate: PII Redaction + Prompt-Injection Quarantine
     -> TimelyRAG Effective-Date Filter (date_of_loss lock)
     -> Layer 3: Two-Stage Clause Retrieval (Bi-Encoder -> BAAI/bge-reranker-v2-m3 hook)
     -> Declarative DMN Rule Engine (FIRST-hit payout math + unit scaling)
     -> NAIC Model 902 Citation Validator (blocks phantom ISO forms)
     -> Human-Governed Abstention (adverse denials / OOS backdates)
     -> Tamper-Evident WORM Audit Ledger (SHA-256 hash chain + OTel spans)