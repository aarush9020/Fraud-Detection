"""Deterministic CSV and testcase artifact exporter adhering strictly to PS-02 schema."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from .assembler import AssembledDataset
from .config import GeneratorConfig, OFFICIAL_APPS_COLUMNS, OFFICIAL_LABELS_COLUMNS


def build_testcases_readme(cfg: GeneratorConfig, n_rings: int, n_fraud: int) -> str:
    """Build testcases/README.md strictly under bfb_checker.py's 300-word limit."""
    pct = 100.0 * n_fraud / cfg.total_applications
    text = f"""# PS-02 Synthetic Test Set

{cfg.total_applications} synthetic Indian loan applications over a {cfg.window_days}-day window starting {cfg.start_date[:10]}, with {n_fraud} ring members ({pct:.2f}%) across {n_rings} coordinated rings. Generated deterministically with seed {cfg.seed} using non-operational identifiers only (no contacts, call logs, SMS, or real PII).

Legitimate traffic includes realistic household and shared-environment reuse (family shared devices, joint payout accounts, assisted/kiosk hubs, SIM upgrades, and repeat honest borrowers) alongside random early-month and promotional activity bumps.

Fraud rings are generated subgraph-first, shuffled prior to ID assignment, and blended with FRAUDAR/CARE-GNN-inspired feature and relation camouflage (including partial link drops and incidental kiosk overlap):

Attack family: shared payout account (rings funneling multiple applicants into 1-3 mule payout accounts across short bursts, multi-day clusters, and distributed low-and-slow schedules)
Attack family: device and SIM farm (shared handset with fresh SIMs, rotating SIM-box pool across devices, and overlapping multi-peak device-SIM matrices with mixed identity mutations)
Attack family: temporal coordinated burst (multi-peak wave rings and bridged twin sub-clusters inspired by HoloScope spike and drop dynamics)
Attack family: multi-relational AML-inspired patterns (application-to-entity scatter-gather, closed cyclic device-SIM-payout loops with low max degree, and gather-scatter bipartite projections adapted from AMLSim without fabricated transaction histories)

All rows conform strictly to the PS-02 schema (`applications.csv`: 11 columns; `labels.csv`: `application_id,ring_id` for ring members only). Labels and attack-family audit metadata are strictly separated from `applications.csv`.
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
