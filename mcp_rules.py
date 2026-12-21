"""
mcp_rules.py — Deterministic MCP-Style Execution Layer & Loop A / Loop B Orchestrator.

Separates probabilistic retrieval from hard deterministic insurance rules ("Answers vs Execution"):
  - Unit-semantics normalization guardrail (prevents $ thousands vs $ raw 1000x errors)
  - Out-of-sequence / backdated endorsement detector
  - NAIC Model 902 Section 7A form-of-record citation validator (zero phantom ISO forms)
  - Deterministic deductible, percentage wind deductible, and sub-limit payout calculator
  - Loop A: Change-Time AI SDLC Regulatory Drift & v1 -> v2 Regression Harness
  - Loop B: Run-Time Claims FNOL-to-Settlement Guardrail with Temporal-style audit steps
"""

from typing import Dict, List, Optional

from kg_engine import (
    StableBetaGraphGate,
    TwoStageClauseRetriever,
    filter_provisions_by_loss_date,
)
from policy_data import (
    INSURANCE_KG_TRIPLES,
    RULE_VERSIONS,
    TEST_CLAIMS,
    ClaimCase,
    PolicyProvision,
)


# ---------------------------------------------------------------------------
# DETERMINISTIC MCP-STYLE TOOLS (Zero LLM Arithmetic / Strict Contracts)
# ---------------------------------------------------------------------------
def tool_normalize_units(raw_amount: float, raw_unit_label: str) -> Dict:
    """MCP Tool 1: Prevents unit-semantics errors (e.g., '$ thousands' read as raw USD)."""
    label = raw_unit_label.upper().strip()
    if label == "USD_THOUSANDS":
        normalized = round(raw_amount * 1000.0, 2)
        return {
            "tool": "mcp.normalize_units",
            "raw_amount": raw_amount,
            "raw_unit_label": raw_unit_label,
            "normalized_usd": normalized,
            "warning": f"Unit scaled x1000 ({raw_amount} USD_THOUSANDS -> ${normalized:,.2f} USD)",
        }
    return {
        "tool": "mcp.normalize_units",
        "raw_amount": raw_amount,
        "raw_unit_label": raw_unit_label,
        "normalized_usd": round(raw_amount, 2),
        "warning": None,
    }


def tool_check_out_of_sequence_endorsement(claim: ClaimCase) -> Dict:
    """MCP Tool 2: Detects endorsements added AFTER date_of_loss and backdated."""
    oos = claim.out_of_sequence_endorsement
    if not oos:
        return {"tool": "mcp.check_oos_endorsement", "oos_detected": False, "detail": None}

    added_date = oos["added_on_system_date"]
    backdated_eff = oos["backdated_effective_date"]
    is_retro_after_loss = (added_date > claim.date_of_loss) and (backdated_eff <= claim.date_of_loss)
    return {
        "tool": "mcp.check_oos_endorsement",
        "oos_detected": is_retro_after_loss,
        "detail": oos["note"] if is_retro_after_loss else None,
    }


def tool_validate_naic_902_citations(
    cited_form_ids: List[str],
    valid_provisions: List[PolicyProvision],
) -> Dict:
    """
    MCP Tool 3 (NAIC Model 902 Section 7A Guardrail):
    Rejects any ISO/AAIS form citation that is NOT present verbatim in the retrieved
    form-of-record catalog for the claim's Date of Loss.
    """
    allowed = {p.form_id for p in valid_provisions}
    invalid = [fid for fid in cited_form_ids if fid not in allowed]
    return {
        "tool": "mcp.validate_naic_902",
        "passed": len(invalid) == 0 and len(cited_form_ids) > 0,
        "cited_forms": cited_form_ids,
        "invalid_phantom_forms": invalid,
    }


def tool_calculate_payout(
    claim: ClaimCase,
    normalized_loss_usd: float,
    rule_cfg: Dict,
) -> Dict:
    """
    MCP Tool 4: Pure deterministic P&C payout math (flat deductible, percentage wind
    deductible, and endorsement sub-limit cap). Never performed by an LLM.
    """
    peril = claim.peril_category
    formula_steps: List[str] = []

    if peril == "sewer_backup":
        has_wb = any(e.startswith("HO 04 95") for e in claim.active_endorsements)
        if not has_wb:
            return {
                "tool": "mcp.calculate_payout",
                "covered": False,
                "deductible_usd": 0.0,
                "sublimit_usd": 0.0,
                "payout_usd": 0.0,
                "governing_form": "HO 00 03 05 11",
                "formula_steps": ["Sewer/drain backup excluded under HO 00 03 A.3.b; no HO 04 95 attached."],
            }
        ded = rule_cfg["water_backup_deductible"]
        sublimit = rule_cfg["water_backup_sublimit"]
        net_after_ded = max(0.0, normalized_loss_usd - ded)
        payout = min(net_after_ded, sublimit)
        formula_steps = [
            f"Rule Version: {rule_cfg['version_id']} ({rule_cfg['circular_ref']})",
            f"Governing Endorsement: {rule_cfg['water_backup_form']}",
            f"Net Loss After Deductible = max(0, ${normalized_loss_usd:,.2f} - ${ded:,.2f}) = ${net_after_ded:,.2f}",
            f"Capped at Sub-Limit = min(${net_after_ded:,.2f}, ${sublimit:,.2f}) = ${payout:,.2f}",
        ]
        return {
            "tool": "mcp.calculate_payout",
            "covered": True,
            "deductible_usd": ded,
            "sublimit_usd": sublimit,
            "payout_usd": round(payout, 2),
            "governing_form": rule_cfg["water_backup_form"],
            "formula_steps": formula_steps,
        }

    if peril == "windstorm":
        has_pct = any(e.startswith("HO 03 51") for e in claim.active_endorsements)
        if has_pct:
            ded = round(claim.coverage_a_limit * rule_cfg["wind_deductible_pct"], 2)
            gov_form = "HO 03 51 05 13"
            formula_steps.append(
                f"Windstorm 2% Percentage Deductible = 2% x ${claim.coverage_a_limit:,.2f} (Cov A) = ${ded:,.2f}"
            )
        else:
            ded = rule_cfg["base_deductible"]
            gov_form = "HO 00 03 05 11"
            formula_steps.append(f"Standard Base Deductible = ${ded:,.2f}")
        payout = max(0.0, normalized_loss_usd - ded)
        formula_steps.append(
            f"Net Payout = max(0, ${normalized_loss_usd:,.2f} - ${ded:,.2f}) = ${payout:,.2f}"
        )
        return {
            "tool": "mcp.calculate_payout",
            "covered": True,
            "deductible_usd": ded,
            "sublimit_usd": claim.coverage_a_limit,
            "payout_usd": round(payout, 2),
            "governing_form": gov_form,
            "formula_steps": formula_steps,
        }

    if peril == "surface_flood":
        return {
            "tool": "mcp.calculate_payout",
            "covered": False,
            "deductible_usd": 0.0,
            "sublimit_usd": 0.0,
            "payout_usd": 0.0,
            "governing_form": "HO 00 03 05 11",
            "formula_steps": [
                "Surface water flood excluded under HO 00 03 Section I - Exclusions (A.3.a).",
                "HO 04 95 Water Backup endorsement explicitly preserves surface flood exclusion.",
                "Adverse decision -> routed to Human Adjuster with NAIC Model 902 citation bundle.",
            ],
        }

    return {
        "tool": "mcp.calculate_payout",
        "covered": None,
        "deductible_usd": 0.0,
        "sublimit_usd": 0.0,
        "payout_usd": 0.0,
        "governing_form": "PENDING_HUMAN_ADJUSTER",
        "formula_steps": ["Cause of loss unresolved or endorsement under investigation; payout held."],
    }


# ---------------------------------------------------------------------------
# LOOP B: RUN-TIME CLAIMS FNOL-TO-SETTLEMENT GUARDRAIL (Temporal-Style Trace)
# ---------------------------------------------------------------------------
def adjudicate_claim(
    claim: ClaimCase,
    retriever: TwoStageClauseRetriever,
    force_rule_version: Optional[str] = None,
) -> Dict:
    """
    Executes the full 5-step Run-Time Claims Guardrail for a single P&C claim:
      Step 1: TimelyRAG effective-date filter (or forced version during SDLC replay)
      Step 2: Deterministic MCP unit normalization + Out-of-Sequence endorsement check
      Step 3: Two-Stage Retrieval (Bi-Encoder -> Cross-Encoder) over governing clauses
      Step 4: Dual Abstention Gate (missing evidence, OOS backdate, or adverse denial)
      Step 5: Deterministic MCP payout math + NAIC Model 902 citation validation
    """
    trace: List[Dict] = []

    gov_version, valid_provs, precedence_chain = filter_provisions_by_loss_date(
        claim.date_of_loss, claim.active_endorsements
    )
    active_version = force_rule_version or gov_version
    rule_cfg = RULE_VERSIONS[active_version]
    trace.append({
        "step": "1_temporal_effective_date_route",
        "status": "OK",
        "detail": (
            f"Date of Loss {claim.date_of_loss} (Reported {claim.date_reported}) -> "
            f"Rule Version {active_version} ({rule_cfg['circular_ref']})"
        ),
    })

    unit_res = tool_normalize_units(claim.claimed_amount, claim.raw_unit_label)
    oos_res = tool_check_out_of_sequence_endorsement(claim)
    trace.append({
        "step": "2_mcp_unit_and_oos_checks",
        "status": "WARN" if (unit_res["warning"] or oos_res["oos_detected"]) else "OK",
        "detail": unit_res["warning"] or oos_res["detail"] or f"Normalized loss: ${unit_res['normalized_usd']:,.2f} USD",
    })

    retrieval = retriever.retrieve(claim.fnol_description, valid_provs, top_k=3)
    top_clause = retrieval["results"][0]
    trace.append({
        "step": "3_two_stage_clause_retrieval",
        "status": "OK",
        "detail": (
            f"Top clause: {top_clause['form_id']} (Cross-Encoder #{top_clause['cross_encoder_rank']}, "
            f"Bi-Encoder #{top_clause['bi_encoder_rank']}, margin={retrieval['top_margin']})"
        ),
    })

    escalation_reasons: List[str] = []
    if oos_res["oos_detected"]:
        escalation_reasons.append(f"Out-of-Sequence Backdated Endorsement: {oos_res['detail']}")
    if not claim.evidence_complete:
        escalation_reasons.append("Missing required evidence (cause-of-loss report pending)")
    if claim.peril_category == "ambiguous_mixed":
        escalation_reasons.append("Anti-Concurrent Causation / mixed peril ambiguity requires adjuster inspection")

    payout_res = tool_calculate_payout(claim, unit_res["normalized_usd"], rule_cfg)
    cited_forms = [top_clause["form_id"]]
    if payout_res["governing_form"] not in ("PENDING_HUMAN_ADJUSTER", top_clause["form_id"]):
        cited_forms.append(payout_res["governing_form"])
    naic_res = tool_validate_naic_902_citations(cited_forms, valid_provs)

    if escalation_reasons:
        decision = "ESCALATE_HUMAN_ADJUSTER"
        decision_reason = " | ".join(escalation_reasons)
    elif payout_res["covered"] is False:
        decision = "ESCALATE_ADVERSE_DENIAL_REVIEW"
        decision_reason = (
            f"Exclusion applies under {payout_res['governing_form']} — routed to Human Adjuster "
            f"with verified NAIC Model 902 citation bundle before issuing denial."
        )
    else:
        decision = f"AUTO_APPROVE_{active_version.upper()}"
        decision_reason = (
            f"Covered under {payout_res['governing_form']} ({active_version}); "
            f"deterministic payout ${payout_res['payout_usd']:,.2f} USD."
        )

    trace.append({
        "step": "4_abstention_and_naic_902_gate",
        "status": "ESCALATE" if "ESCALATE" in decision else "PASS",
        "detail": f"Decision={decision} | NAIC-902 Catalog Valid={naic_res['passed']}",
    })

    return {
        "claim_id": claim.claim_id,
        "policy_id": claim.policy_id,
        "insured_name": claim.insured_name,
        "date_of_loss": claim.date_of_loss,
        "date_reported": claim.date_reported,
        "governing_version": active_version,
        "decision": decision,
        "decision_reason": decision_reason,
        "normalized_loss_usd": unit_res["normalized_usd"],
        "unit_warning": unit_res["warning"],
        "payout": payout_res,
        "precedence_chain": precedence_chain,
        "retrieval": retrieval,
        "naic_902_validation": naic_res,
        "audit_trace": trace,
    }


# ---------------------------------------------------------------------------
# LOOP A: CHANGE-TIME AI SDLC REGULATORY DRIFT & REGRESSION HARNESS (v1 -> v2)
# ---------------------------------------------------------------------------
def run_sdlc_regulatory_regression(
    claims: List[ClaimCase] = TEST_CLAIMS,
    retriever: Optional[TwoStageClauseRetriever] = None,
    gate: Optional[StableBetaGraphGate] = None,
) -> Dict:
    """
    Simulates deploying State DOI Circular TX-DOI-2026-07 (v1 -> v2):
      1. Runs Stable-Beta Build-Time Graph Quality Gate (mu-pruning + Delta-mu diagnostic).
      2. Replays every claim under v1 vs v2 to measure exact dollar impact & verify
         ZERO unintended drift on non-target perils (windstorm, flood, OOS).
      3. Blocks auto-deploy if any adversarial semantic conflict remains unresolved
         for BA/Legal sign-off.
    """
    retriever = retriever or TwoStageClauseRetriever(use_hf_models=False)
    gate = gate or StableBetaGraphGate(dim=8, tau=0.5, seed=42)
    kg_audit = gate.audit_and_prune(INSURANCE_KG_TRIPLES)

    diffs: List[Dict] = []
    total_delta_usd = 0.0
    unintended_regressions = 0

    for clm in claims:
        res_v1 = adjudicate_claim(clm, retriever, force_rule_version="v1")
        res_v2 = adjudicate_claim(clm, retriever, force_rule_version="v2")
        p1 = res_v1["payout"]["payout_usd"]
        p2 = res_v2["payout"]["payout_usd"]
        delta = round(p2 - p1, 2)
        total_delta_usd += delta

        is_target_peril = clm.peril_category == "sewer_backup"
        regression_flag = (not is_target_peril) and (delta != 0.0)
        if regression_flag:
            unintended_regressions += 1

        live_res = adjudicate_claim(clm, retriever)
        diffs.append({
            "claim_id": clm.claim_id,
            "date_of_loss": clm.date_of_loss,
            "peril": clm.peril_category,
            "v1_payout_usd": p1,
            "v2_payout_usd": p2,
            "delta_usd": delta,
            "live_routed_version": live_res["governing_version"],
            "live_payout_usd": live_res["payout"]["payout_usd"],
            "unintended_regression": regression_flag,
        })

    has_semantic_conflict = kg_audit["semantic_conflicts_flagged"] > 0
    if unintended_regressions > 0:
        release_gate = "BLOCKED_REGRESSION_FAILURE"
    elif kg_audit["delta_mu"] < 0.40:
        release_gate = "BLOCKED_LOW_DELTA_MU"
    elif has_semantic_conflict:
        release_gate = "HOLD_FOR_BA_SEMANTIC_SIGNOFF"
    else:
        release_gate = "READY_TO_DEPLOY_V2"

    return {
        "circular_id": "TX-DOI-2026-07",
        "patch_summary": "HO 04 95 Water Backup: sub-limit $5,000 -> $10,000 | deductible $500 -> $1,000 (eff. 2026-07-01)",
        "release_gate_status": release_gate,
        "unintended_regressions": unintended_regressions,
        "total_simulated_delta_usd": round(total_delta_usd, 2),
        "kg_gate_summary": {
            "total_triples": kg_audit["total_triples"],
            "retained_count": kg_audit["retained_count"],
            "pruned_count": kg_audit["pruned_count"],
            "semantic_conflicts_flagged": kg_audit["semantic_conflicts_flagged"],
            "mu_clean_mean": kg_audit["mu_clean_mean"],
            "mu_noisy_mean": kg_audit["mu_noisy_mean"],
            "delta_mu": kg_audit["delta_mu"],
            "pruned_triples": [
                {"triple": f"({p.head}, {p.relation}, {p.tail})", "mu": p.mu, "noise_type": p.noise_type}
                for p in kg_audit["pruned_triples"]
            ],
            "flagged_conflicts": [
                {"triple": f"({f.head}, {f.relation}, {f.tail})", "mu": f.mu, "reason": "Opposite relation on same (head, tail) -> Cross-Encoder / BA review"}
                for f in kg_audit["flagged_conflicts"]
            ],
        },
        "regression_diffs": diffs,
    }


if __name__ == "__main__":
    print("=== LOOP A: AI SDLC REGULATORY DRIFT & REGRESSION (TX-DOI-2026-07) ===")
    reg = run_sdlc_regulatory_regression()
    print(f"Release Gate : {reg['release_gate_status']}")
    print(f"Delta-mu     : {reg['kg_gate_summary']['delta_mu']} | Pruned: {reg['kg_gate_summary']['pruned_count']} | Flagged Conflicts: {reg['kg_gate_summary']['semantic_conflicts_flagged']}")
    print(f"Regressions  : {reg['unintended_regressions']} unintended")
    for d in reg["regression_diffs"]:
        print(
            f"  {d['claim_id']} ({d['date_of_loss']}, {d['peril']:15s}) | "
            f"v1=${d['v1_payout_usd']:8,.2f} -> v2=${d['v2_payout_usd']:8,.2f} "
            f"(delta=${d['delta_usd']:+8,.2f}) | Live={d['live_routed_version']} (${d['live_payout_usd']:,.2f})"
        )

    print("\n=== LOOP B: LIVE CLAIMS GUARDRAIL VERDICTS ===")
    ret = TwoStageClauseRetriever(use_hf_models=False)
    for clm in TEST_CLAIMS:
        out = adjudicate_claim(clm, ret)
        print(
            f"  {out['claim_id']} | ver={out['governing_version']} | {out['decision']:30s} | "
            f"payout=${out['payout']['payout_usd']:8,.2f} | NAIC902={out['naic_902_validation']['passed']}"
        )