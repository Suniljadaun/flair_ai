"""
policy_data.py — Authentic P&C Homeowners (HO-3) Policy Provisions, Temporal Rules,
Knowledge Graph Triples (Clean + Legacy-Migration Noise), and Edge-Case Claims.

Implements two industry-standard 2026 baseline guardrails right in the data layer:
  1. StrucChunk (Whole-Provision Chunking): Never splits an exclusion from its carve-back/exception.
  2. TimelyRAG (Effective-Date Versioning): Every policy form, endorsement, and regulatory rule
     carries [effective_start, effective_end] intervals so claims are adjudicated against the
     exact version active on the Date of Loss (v1 vs v2), not blindly against "latest".
"""

from dataclasses import dataclass
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# 1. WHOLE-PROVISION POLICY & ENDORSEMENT CATALOG (NAIC Model 902 Form-of-Record)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PolicyProvision:
    form_id: str                 # Official ISO form number (e.g., "HO 00 03 05 11")
    section: str                 # Exact section reference for NAIC Model 902 Sec 7A
    title: str
    version: str                 # "v1" (pre-circular) or "v2" (post-circular)
    effective_start: str         # YYYY-MM-DD
    effective_end: str           # YYYY-MM-DD
    provision_type: str          # "base_coverage" | "exclusion" | "endorsement_override" | "regulatory_circular"
    modifies_form: Optional[str] # Precedence edge: which base form/section this overrides
    text: str                    # Whole provision (never split from its exception!)


PROVISION_CATALOG: List[PolicyProvision] = [
    # --- Base HO-3 Form (Active across both v1 & v2) ---
    PolicyProvision(
        form_id="HO 00 03 05 11",
        section="Section I - Perils Insured Against (A.2.c.6)",
        title="Base Dwelling Coverage & Sudden Plumbing Discharge Carve-Back",
        version="v1",
        effective_start="2025-01-01",
        effective_end="2027-12-31",
        provision_type="base_coverage",
        modifies_form=None,
        text=(
            "Coverage A (Dwelling) insures against direct physical loss to property. "
            "We do not cover loss caused by constant or repeated seepage or leakage of water "
            "over a period of weeks, months, or years. EXCEPTION (Carve-Back): We DO cover "
            "sudden and accidental discharge or overflow of water or steam from within a "
            "plumbing, heating, air conditioning, or household appliance system."
        ),
    ),
    PolicyProvision(
        form_id="HO 00 03 05 11",
        section="Section I - Exclusions (A.3.a-b)",
        title="Base Water Exclusion (Surface Flood & Sewer/Drain Backup)",
        version="v1",
        effective_start="2025-01-01",
        effective_end="2027-12-31",
        provision_type="exclusion",
        modifies_form=None,
        text=(
            "We do not insure for loss caused directly or indirectly by Water Damage, meaning: "
            "(a) Flood, surface water, waves, tidal water, or overflow of a body of water; "
            "(b) Water or water-borne material which backs up through sewers or drains or "
            "which overflows or is discharged from a sump, sump pump, or related equipment. "
            "Anti-Concurrent Causation: Such loss is excluded regardless of any other cause "
            "or event contributing concurrently or in any sequence to the loss."
        ),
    ),

    # --- Water Backup Endorsement v1 (Before July 1, 2026 State Regulatory Circular) ---
    PolicyProvision(
        form_id="HO 04 95 01 25",
        section="Endorsement - Limited Water Backup & Sump Discharge (v1)",
        title="Water Backup Endorsement v1 ($5,000 Sub-Limit, $500 Deductible)",
        version="v1",
        effective_start="2025-01-01",
        effective_end="2026-06-30",
        provision_type="endorsement_override",
        modifies_form="HO 00 03 05 11",
        text=(
            "THIS ENDORSEMENT MODIFIES AND SUPERSEDES Section I - Exclusions (A.3.b) of HO 00 03 05 11. "
            "We insure up to a sub-limit of $5,000 for direct physical loss to covered property caused by "
            "water or water-borne material which backs up through sewers or drains or overflows from a sump pump. "
            "A special deductible of $500 applies. IMPORTANT: Surface water flood under A.3.a remains EXCLUDED."
        ),
    ),

    # --- Water Backup Endorsement v2 (After State DOI Circular TX-2026-07 Effective July 1, 2026) ---
    PolicyProvision(
        form_id="HO 04 95 07 26",
        section="Endorsement - Limited Water Backup & Sump Discharge (v2 - TX-2026-07)",
        title="Water Backup Endorsement v2 ($10,000 Mandatory Floor, $1,000 Deductible)",
        version="v2",
        effective_start="2026-07-01",
        effective_end="2027-12-31",
        provision_type="endorsement_override",
        modifies_form="HO 00 03 05 11",
        text=(
            "MANDATED BY STATE DOI CIRCULAR TX-2026-07 (Effective 2026-07-01). "
            "THIS ENDORSEMENT MODIFIES AND SUPERSEDES HO 04 95 01 25 and Section I - Exclusions (A.3.b). "
            "Minimum water backup and sump overflow sub-limit is raised from $5,000 to $10,000, "
            "with a standard $1,000 water-backup deductible. Surface water flood under A.3.a remains EXCLUDED."
        ),
    ),

    # --- Windstorm / Hail Percentage Deductible Endorsement ---
    PolicyProvision(
        form_id="HO 03 51 05 13",
        section="Endorsement - Calendar Year Hurricane / Windstorm Percentage Deductible",
        title="Windstorm 2% Coverage A Percentage Deductible",
        version="v1",
        effective_start="2025-01-01",
        effective_end="2027-12-31",
        provision_type="endorsement_override",
        modifies_form="HO 00 03 05 11",
        text=(
            "THIS ENDORSEMENT MODIFIES the standard flat deductible of HO 00 03 05 11 for losses "
            "caused by Windstorm or Hail. Instead of the flat $1,000 deductible, a percentage deductible "
            "equal to 2% of the Coverage A (Dwelling) limit applies to direct physical wind/hail damage."
        ),
    ),
]


# ---------------------------------------------------------------------------
# 2. VERSIONED DETERMINISTIC RULE TABLES (Used by MCP Engine & SDLC Diff)
# ---------------------------------------------------------------------------
RULE_VERSIONS: Dict[str, Dict] = {
    "v1": {
        "version_id": "v1",
        "effective_start": "2025-01-01",
        "effective_end": "2026-06-30",
        "circular_ref": "ISO-BASE-2025",
        "water_backup_form": "HO 04 95 01 25",
        "water_backup_sublimit": 5000.0,
        "water_backup_deductible": 500.0,
        "base_deductible": 1000.0,
        "wind_deductible_pct": 0.02,
        "surface_flood_covered": False,
    },
    "v2": {
        "version_id": "v2",
        "effective_start": "2026-07-01",
        "effective_end": "2027-12-31",
        "circular_ref": "TX-DOI-2026-07",
        "water_backup_form": "HO 04 95 07 26",
        "water_backup_sublimit": 10000.0,
        "water_backup_deductible": 1000.0,
        "base_deductible": 1000.0,
        "wind_deductible_pct": 0.02,
        "surface_flood_covered": False,
    },
}


# ---------------------------------------------------------------------------
# 3. INSURANCE KNOWLEDGE GRAPH TRIPLES (Clean + Legacy-Migration Noise)
#    Used by Loop A (Stable-Beta Build-Time Quality Gate) to demonstrate:
#      - Clean structural edges (high mu -> retained)
#      - Legacy migration / NLP extraction injection noise (low mu -> pruned!)
#      - Adversarial semantic opposite (similar geometry -> flagged for Cross-Encoder!)
# ---------------------------------------------------------------------------
@dataclass
class KGTriple:
    head: str
    relation: str
    tail: str
    version: str               # "v1", "v2", or "all"
    source: str                # Provenance (form ID or "legacy_ocr_migration")
    is_clean_ground_truth: bool
    noise_type: str            # "none" | "injection" | "corruption" | "adversarial_opposite"


INSURANCE_KG_TRIPLES: List[KGTriple] = [
    # --- Clean Governing Triples ---
    KGTriple("HO_00_03", "covers", "sudden_plumbing_discharge", "all", "HO 00 03 05 11", True, "none"),
    KGTriple("HO_00_03", "excludes", "surface_water_flood", "all", "HO 00 03 05 11", True, "none"),
    KGTriple("HO_00_03", "excludes", "sewer_drain_backup", "all", "HO 00 03 05 11", True, "none"),
    KGTriple("HO_00_03", "excludes", "repeated_water_seepage", "all", "HO 00 03 05 11", True, "none"),
    KGTriple("HO_04_95_v1", "supersedes", "sewer_drain_backup_exclusion", "v1", "HO 04 95 01 25", True, "none"),
    KGTriple("HO_04_95_v1", "covers_with_sublimit", "sewer_drain_backup", "v1", "HO 04 95 01 25", True, "none"),
    KGTriple("HO_04_95_v2", "supersedes", "HO_04_95_v1", "v2", "HO 04 95 07 26", True, "none"),
    KGTriple("HO_04_95_v2", "covers_with_sublimit", "sewer_drain_backup", "v2", "HO 04 95 07 26", True, "none"),
    KGTriple("HO_03_51", "modifies_deductible", "windstorm_hail_peril", "all", "HO 03 51 05 13", True, "none"),
    KGTriple("TX_DOI_2026_07", "mandates", "HO_04_95_v2", "v2", "TX-DOI-2026-07", True, "none"),
    KGTriple("HO_04_95_v1", "preserves_exclusion", "surface_water_flood", "v1", "HO 04 95 01 25", True, "none"),
    KGTriple("HO_04_95_v2", "preserves_exclusion", "surface_water_flood", "v2", "HO 04 95 07 26", True, "none"),

    # --- Legacy Migration / OCR Extraction Injection Noise (Stable-Beta catches & prunes!) ---
    KGTriple("HO_03_51", "covers_with_sublimit", "sewer_drain_backup", "all", "legacy_ocr_migration", False, "injection"),
    KGTriple("TX_DOI_2026_07", "modifies_deductible", "sudden_plumbing_discharge", "v2", "legacy_ocr_migration", False, "injection"),
    KGTriple("HO_00_03", "mandates", "windstorm_hail_peril", "all", "legacy_ocr_migration", False, "injection"),
    KGTriple("HO_04_95_v1", "supersedes", "HO_04_95_v2", "v2", "legacy_ocr_migration", False, "corruption"),

    # --- Adversarial Semantic Opposite (Hard Geometry Boundary -> Handled by Cross-Encoder!) ---
    KGTriple("HO_04_95_v2", "covers", "surface_water_flood", "v2", "ambiguous_ocr_extract", False, "adversarial_opposite"),
]


# ---------------------------------------------------------------------------
# 4. FIVE REALISTIC P&C TEST CLAIMS (Covering All 8 Production Edge Cases)
# ---------------------------------------------------------------------------
@dataclass
class ClaimCase:
    claim_id: str
    policy_id: str
    insured_name: str
    state: str
    coverage_a_limit: float      # Dwelling limit in raw USD (unit-normalized)
    date_of_loss: str            # YYYY-MM-DD (drives Temporal Effective-Date routing!)
    date_reported: str           # YYYY-MM-DD (can be months after loss!)
    peril_category: str          # "sewer_backup" | "surface_flood" | "windstorm" | "plumbing_burst" | "ambiguous_mixed"
    claimed_amount: float        # Raw USD (or scaled if raw_unit_label == "USD_THOUSANDS")
    raw_unit_label: str          # Tests unit-semantics guardrail (e.g. "USD" vs "USD_THOUSANDS")
    active_endorsements: List[str]
    out_of_sequence_endorsement: Optional[Dict] = None
    fnol_description: str = ""
    evidence_complete: bool = True
    expected_outcome: str = ""   # For test_suite verification


TEST_CLAIMS: List[ClaimCase] = [
    # Case 1: Temporal Version Boundary (Loss BEFORE July 1, 2026, Reported AFTER!)
    ClaimCase(
        claim_id="CLM-2026-001",
        policy_id="POL-TX-88412",
        insured_name="R. Alvarez",
        state="TX",
        coverage_a_limit=400000.0,
        date_of_loss="2026-06-18",       # v1 period!
        date_reported="2026-07-12",      # Reported in v2 period -> traps naive "latest" RAG!
        peril_category="sewer_backup",
        claimed_amount=9200.0,
        raw_unit_label="USD",
        active_endorsements=["HO 04 95"],
        fnol_description=(
            "Basement drain backed up after municipal sewer blockage on June 18, 2026. "
            "Water damaged drywall and flooring. Homeowner filed claim on July 12 after returning from travel."
        ),
        evidence_complete=True,
        expected_outcome="APPROVE_WITH_SUBLIMIT_V1",
    ),

    # Case 2: Post-Circular Water Backup (Loss AFTER July 1, 2026 -> Uses v2!)
    ClaimCase(
        claim_id="CLM-2026-002",
        policy_id="POL-TX-90315",
        insured_name="M. Chen",
        state="TX",
        coverage_a_limit=450000.0,
        date_of_loss="2026-07-22",       # v2 period!
        date_reported="2026-07-23",
        peril_category="sewer_backup",
        claimed_amount=9200.0,
        raw_unit_label="USD",
        active_endorsements=["HO 04 95"],
        fnol_description=(
            "Sump pump failed and backed up into finished basement utility room on July 22, 2026. "
            "Licensed plumber confirmed sump overflow with no exterior surface flooding."
        ),
        evidence_complete=True,
        expected_outcome="APPROVE_WITH_SUBLIMIT_V2",
    ),

    # Case 3: Subtle Legal Opposite + Adverse Decision -> Mandatory NAIC 902 + Human Review!
    ClaimCase(
        claim_id="CLM-2026-003",
        policy_id="POL-TX-77104",
        insured_name="D. Patel",
        state="TX",
        coverage_a_limit=500000.0,
        date_of_loss="2026-08-05",
        date_reported="2026-08-06",
        peril_category="surface_flood",
        claimed_amount=18500.0,
        raw_unit_label="USD",
        active_endorsements=["HO 04 95"],
        fnol_description=(
            "Heavy creek overflow sent muddy surface water across the yard and through the ground-floor "
            "sliding door. Insured asks to apply their HO 04 95 Water Backup endorsement."
        ),
        evidence_complete=True,
        expected_outcome="ESCALATE_ADVERSE_DENIAL_REVIEW",
    ),

    # Case 4: Windstorm 2% Percentage Deductible + Unit Semantics Guardrail ("$ thousands")
    ClaimCase(
        claim_id="CLM-2026-004",
        policy_id="POL-TX-65209",
        insured_name="K. Brooks",
        state="TX",
        coverage_a_limit=400000.0,
        date_of_loss="2026-08-14",
        date_reported="2026-08-15",
        peril_category="windstorm",
        claimed_amount=24.5,             # Stated in $ thousands!
        raw_unit_label="USD_THOUSANDS",  # Unit-semantics guardrail must normalize to $24,500!
        active_endorsements=["HO 03 51"],
        fnol_description=(
            "Severe hail and windstorm tore off roof shingles and damaged attic decking. "
            "Contractor estimate submitted on summary sheet in $ thousands (24.5)."
        ),
        evidence_complete=True,
        expected_outcome="APPROVE_WIND_PCT_DEDUCTIBLE",
    ),

    # Case 5: Out-of-Sequence Backdated Endorsement + Missing Cause-of-Loss Report -> Escalate!
    ClaimCase(
        claim_id="CLM-2026-005",
        policy_id="POL-TX-51988",
        insured_name="S. Nair",
        state="TX",
        coverage_a_limit=380000.0,
        date_of_loss="2026-07-04",
        date_reported="2026-07-10",
        peril_category="ambiguous_mixed",
        claimed_amount=14000.0,
        raw_unit_label="USD",
        active_endorsements=["HO 04 95"],
        out_of_sequence_endorsement={
            "endorsement_id": "HO 04 95",
            "added_on_system_date": "2026-07-08",
            "backdated_effective_date": "2026-07-01",
            "note": "Endorsement added 4 days AFTER loss date but backdated to July 1.",
        },
        fnol_description=(
            "Water entered lower level during storm; unclear whether caused by burst interior supply "
            "pipe, sewer backup, or exterior runoff. Engineer cause-of-loss report still pending."
        ),
        evidence_complete=False,
        expected_outcome="ESCALATE_AMBIGUOUS_OR_OOS",
    ),
]


if __name__ == "__main__":
    clean = sum(1 for t in INSURANCE_KG_TRIPLES if t.is_clean_ground_truth)
    noisy = len(INSURANCE_KG_TRIPLES) - clean
    print(f"Loaded {len(PROVISION_CATALOG)} whole-provision policy clauses.")
    print(f"Loaded {len(INSURANCE_KG_TRIPLES)} KG triples ({clean} clean, {noisy} noisy/adversarial).")
    print(f"Loaded {len(TEST_CLAIMS)} edge-case P&C claims across versions {list(RULE_VERSIONS.keys())}.")