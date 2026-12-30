"""Deterministic CSV and testcase artifact exporter adhering strictly to PS-02 schema."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from .assembler import AssembledDataset
from .config import GeneratorConfig, OFFICIAL_APPS_COLUMNS, OFFICIAL_LABELS_COLUMNS


def build_testcases_readme(cfg: GeneratorConfig, n_rings: int, n_fraud: int) -> str:
    """Build testcases/README.md strictly under the 300-word limit with honest citations."""
    pct = 100.0 * n_fraud / cfg.total_applications
    subtypes = {r.subtype for r in cfg.rings}
    pool = ", rotating phone pool" if "rotating_phone_pool" in subtypes else ""
    hop = "; in another ring one person applies 12 times from new PINs" if "pin_hopping_identity" in subtypes else ""
    traps = (" Honest look-alikes are included: agent kiosk sessions, relatives sharing a phone in one evening and "
             "reissued mobile numbers; their rates are our assumptions, not public statistics."
             if cfg.legit_kiosk_session_rate else "")
    text = f"""# PS-02 Synthetic Test Set

{cfg.total_applications} synthetic Tier 2-4 Indian loan applications over an {cfg.window_days}-day window starting {cfg.start_date[:10]}, with {n_fraud} ring members ({pct:.2f}%, set within the challenge's 2%-10% rule; public RBI fraud statistics cover Rs. 1 lakh+ frauds and do not establish a small-ticket base rate) across {n_rings} rings. Generated deterministically (seed {cfg.seed}) using only fields permitted under RBI (Digital Lending) Directions, 2025 and Google Play Personal Loans policy (no contacts, call logs, SMS, or real PII).

Background traffic adapts PaySim/AMLSim methodology: mixed-rounded Rs. 1,000-50,000 tickets, 24-hour diurnal curves with payday/promo spikes, strict 1-to-1 account-to-IFSC binding with ~5% honest domestic-migration IFSC/PIN mismatches, and low-degree benign reuse (shared family phones, rare joint accounts, single-PIN web kiosks, SIM upgrades, and repeat honest borrowers with occasional name variants).{traps}

Fraud rings keep most payout/SIM degrees <= 3 via chains/loops and include zero-entity lockstep members:

Attack family: shared payout account (compact mule funnel and low-degree chained payout rings)
Attack family: device and SIM farm (bridged handsets, small SIM ring{pool}, and low-degree device-SIM relay chain)
Attack family: temporal coordinated burst (HoloScope-inspired spike-and-drop and multi-peak waves with hidden lockstep members)
Attack family: multi-relational AML-inspired patterns (degree-2 closed cyclic chain and low-degree scatter-gather adapted from AMLSim)
Attack family: identity camouflage (zero exact ID reuse: fuzzy name/DOB clones in a tight burst{hop})

All rows follow the 11-column schema; labels and audit metadata are strictly separated.
"""
    word_count = len(text.split())
    if word_count > 295:
        raise ValueError(f"Generated testcases/README.md too long ({word_count} words > 300 limit)")
    return text


def export_dataset(
    dataset: AssembledDataset,
    cfg: GeneratorConfig,
    ring_summaries: List[dict],
    camo_stats: dict,
    benign_promo_days: List[str],
    output_dir: str | Path,
) -> dict:
    """Export testcases/ (official PS-02 files) and audit/ (separate internal metadata)."""
    out = Path(output_dir)
    tc_dir = out / "testcases"
    audit_dir = out / "audit"
    tc_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    apps_path = tc_dir / "applications.csv"
    labels_path = tc_dir / "labels.csv"
    readme_path = tc_dir / "README.md"
    meta_path = audit_dir / "ring_metadata.json"

    # Enforce strict exact column ordering & LF line endings for determinism
    dataset.applications_df[OFFICIAL_APPS_COLUMNS].to_csv(
        apps_path, index=False, lineterminator="\n"
    )
    dataset.labels_df[OFFICIAL_LABELS_COLUMNS].to_csv(
        labels_path, index=False, lineterminator="\n"
    )

    readme_text = build_testcases_readme(
        cfg=cfg,
        n_rings=int(dataset.labels_df["ring_id"].nunique()),
        n_fraud=int(len(dataset.labels_df)),
    )
    with open(readme_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(readme_text)

    # Separate internal audit metadata (NOT inside testcases/ to prevent accidental ingestion)
    meta = {
        "seed": cfg.seed,
        "total_applications": cfg.total_applications,
        "fraud_count": int(len(dataset.labels_df)),
        "fraud_rate": round(len(dataset.labels_df) / cfg.total_applications, 6),
        "window_days": cfg.window_days,
        "benign_promo_days": benign_promo_days,
        "camouflage_stats": camo_stats,
        "rings": ring_summaries,
        "note": "INTERNAL AUDIT ONLY. Must never be exposed to a fraud detector during scoring.",
    }
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2)

    return {
        "applications_csv": str(apps_path),
        "labels_csv": str(labels_path),
        "testcases_readme": str(readme_path),
        "ring_metadata_json": str(meta_path),
    }
