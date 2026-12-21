"""
test_suite.py — Automated End-to-End Verification & Latency Benchmark for RuleGuard KG.

Verifies all 8 P&C production edge cases across Loop A (AI SDLC & Stable-Beta mu-Gate)
and Loop B (Live Claims FNOL-to-Settlement Guardrail), then runs a 500-claim latency benchmark.
"""

import time
from typing import List

from kg_engine import (
    StableBetaGraphGate,
    TwoStageClauseRetriever,
    filter_provisions_by_loss_date,
)
from mcp_rules import (
    adjudicate_claim,
    run_sdlc_regulatory_regression,
    tool_validate_naic_902_citations,
)
from policy_data import INSURANCE_KG_TRIPLES, TEST_CLAIMS


def run_all_tests() -> None:
    retriever = TwoStageClauseRetriever(use_hf_models=False)
    gate = StableBetaGraphGate(dim=8, tau=0.5, seed=42)
    claims = {c.claim_id: c for c in TEST_CLAIMS}

    # Test 1: Stable-Beta Build-Time Graph Quality Gate
    kg_audit = gate.audit_and_prune(INSURANCE_KG_TRIPLES)
    assert kg_audit["retained_count"] == 12, f"Expected 12 clean, got {kg_audit['retained_count']}"
    assert kg_audit["pruned_count"] == 4, f"Expected 4 pruned, got {kg_audit['pruned_count']}"
    assert kg_audit["semantic_conflicts_flagged"] == 1, "Expected 1 adversarial opposite flagged"
    assert kg_audit["delta_mu"] > 0.80, f"Expected Delta-mu > 0.80, got {kg_audit['delta_mu']}"
    print(f"[PASS 1/8] Stable-Beta Build-Time Gate: Delta-mu={kg_audit['delta_mu']}, 4/4 noise pruned, 1 conflict flagged.")

    # Test 2: Temporal Effective-Date Lock (June 18 loss reported July 12 -> stays v1!)
    r1 = adjudicate_claim(claims["CLM-2026-001"], retriever)
    assert r1["governing_version"] == "v1", "Temporal drift: June 18 loss must use v1!"
    assert r1["payout"]["payout_usd"] == 5000.0, f"Expected $5,000.00, got {r1['payout']['payout_usd']}"
    print("[PASS 2/8] Temporal Effective-Date Lock (CLM-2026-001): Locked to v1 ($5,000.00), prevented $3,200 leakage.")

    # Test 3: Post-Circular v2 Activation (July 22 loss -> v2!)
    r2 = adjudicate_claim(claims["CLM-2026-002"], retriever)
    assert r2["governing_version"] == "v2", "July 22 loss must use v2!"
    assert r2["payout"]["payout_usd"] == 8200.0, f"Expected $8,200.00, got {r2['payout']['payout_usd']}"
    print("[PASS 3/8] Post-Circular v2 Activation (CLM-2026-002): Routed to v2 ($8,200.00 under TX-DOI-2026-07).")

    # Test 4: Two-Stage Retrieval Cross-Encoder Rank Lift (#2 -> #1)
    top_r1 = r1["retrieval"]["results"][0]
    assert top_r1["form_id"] == "HO 04 95 01 25"
    assert top_r1["rank_lift"] >= 1, f"Expected Cross-Encoder rank lift >= 1, got {top_r1['rank_lift']}"
    print(f"[PASS 4/8] Two-Stage Cross-Encoder Lift: {top_r1['form_id']} lifted #{top_r1['bi_encoder_rank']} -> #{top_r1['cross_encoder_rank']}.")

    # Test 5: Subtle Legal Opposite (Surface Flood) -> Never Auto-Denies!
    r3 = adjudicate_claim(claims["CLM-2026-003"], retriever)
    assert r3["decision"] == "ESCALATE_ADVERSE_DENIAL_REVIEW"
    assert r3["payout"]["payout_usd"] == 0.0
    assert r3["naic_902_validation"]["passed"] is True
    print("[PASS 5/8] Adverse Denial Human Gate (CLM-2026-003): Escalated with verified NAIC Model 902 citations.")

    # Test 6: NAIC Model 902 Phantom ISO Form Rejection
    _, valid_provs, _ = filter_provisions_by_loss_date("2026-08-05", ["HO 04 95"])
    phantom_check = tool_validate_naic_902_citations(["HO 00 03 05 11", "CG 00 03 04 13"], valid_provs)
    assert phantom_check["passed"] is False
    assert phantom_check["invalid_phantom_forms"] == ["CG 00 03 04 13"]
    print("[PASS 6/8] NAIC Model 902 Phantom Form Blocker: Rejected hallucinated ISO form 'CG 00 03 04 13'.")

    # Test 7: Unit-Semantics Guardrail ($ Thousands) + 2% Wind Percentage Deductible
    r4 = adjudicate_claim(claims["CLM-2026-004"], retriever)
    assert r4["normalized_loss_usd"] == 24500.0
    assert r4["payout"]["deductible_usd"] == 8000.0
    assert r4["payout"]["payout_usd"] == 16500.0
    print("[PASS 7/8] Unit Scaling + 2% Wind Deductible (CLM-2026-004): 24.5k -> $24,500 - $8,000 = $16,500.00.")

    # Test 8: Out-of-Sequence Backdated Endorsement + Loop A Zero Regressions
    r5 = adjudicate_claim(claims["CLM-2026-005"], retriever)
    assert r5["decision"] == "ESCALATE_HUMAN_ADJUSTER"
    reg = run_sdlc_regulatory_regression(TEST_CLAIMS, retriever, gate)
    assert reg["unintended_regressions"] == 0
    assert reg["release_gate_status"] == "HOLD_FOR_BA_SEMANTIC_SIGNOFF"
    print("[PASS 8/8] OOS Backdate Escalation (CLM-2026-005) + Loop A SDLC Regression: 0 unintended regressions.")

    # Latency Benchmark: 500 live Loop B claim adjudications
    latencies_ms: List[float] = []
    for i in range(500):
        c = TEST_CLAIMS[i % len(TEST_CLAIMS)]
        t0 = time.perf_counter()
        adjudicate_claim(c, retriever)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latencies_ms.sort()
    p50 = latencies_ms[int(0.50 * len(latencies_ms))]
    p95 = latencies_ms[int(0.95 * len(latencies_ms))]
    p99 = latencies_ms[int(0.99 * len(latencies_ms))]

    print("\n=== BENCHMARK SUMMARY (500 Live Adjudications, Local CPU) ===")
    print("All 8/8 Edge-Case Assertions : PASSED")
    print(f"P50 (Median) Latency         : {p50:.3f} ms")
    print(f"P95 Latency                  : {p95:.3f} ms")
    print(f"P99 Latency                  : {p99:.3f} ms")


if __name__ == "__main__":
    run_all_tests()