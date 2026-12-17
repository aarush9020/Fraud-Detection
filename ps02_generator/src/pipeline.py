"""End-to-end orchestration pipeline for the PS-02 synthetic loan application generator."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

from .applicant import SyntheticApplicantGenerator
from .assembler import DatasetAssembler
from .camouflage import CamouflageEngine
from .config import GeneratorConfig
from .entities import EntityManager
from .exporter import export_dataset
from .fraud_rings import FraudRingGenerator
from .legitimate import LegitimateGenerator
from .temporal import TemporalGenerator
from .validator import validate_and_report


def generate_dataset(
    cfg: GeneratorConfig,
    output_dir: str | Path,
    write_report: bool = True,
) -> Tuple[dict, dict, str]:
    """Run complete reproducible generation, export, and validation pipeline."""
    cfg.validate()
    rng = np.random.default_rng(cfg.seed)

    entity_mgr = EntityManager(rng=rng, hash_salt=f"bfb-ps02-seed{cfg.seed}")
    applicant_gen = SyntheticApplicantGenerator(
        rng=rng,
        min_amount=cfg.min_amount,
        max_amount=cfg.max_amount,
        amount_step=cfg.amount_grid_step,
        common_name_boost=cfg.legit_name_collision_boost,
    )
    temporal_gen = TemporalGenerator(
        rng=rng,
        start_iso=cfg.start_date,
        window_days=cfg.window_days,
        burst_intensity=cfg.temporal_burst_intensity,
        background_salary_spike_strength=cfg.background_salary_spike_strength,
    )

    total_fraud = sum(r.size for r in cfg.rings)
    legit_count = cfg.total_applications - total_fraud

    # Step 1: Legitimate applications + realistic benign entity sharing
    legit_gen = LegitimateGenerator(rng, cfg, applicant_gen, entity_mgr, temporal_gen)
    legit_records = legit_gen.generate(legit_count)

    # Step 2: Coordinated fraud rings (built subgraph-first)
    fraud_gen = FraudRingGenerator(rng, cfg, applicant_gen, entity_mgr, temporal_gen)
    fraud_records, ring_summaries = fraud_gen.generate_all()

    # Step 3: Camouflage & adversarial variation (partial links, hub mingling, feature blending)
    camo_engine = CamouflageEngine(rng, cfg, applicant_gen, entity_mgr)
    camo_stats = camo_engine.apply(
        legit_records=legit_records,
        fraud_records=fraud_records,
        kiosk_device_ids=legit_gen.kiosk_device_ids,
        household_payout_ids=legit_gen.household_payout_ids,
        shared_sim_ids=legit_gen.shared_sim_ids,
    )

    # Step 4: Deterministic shuffle + ID assignment + label separation
    assembler = DatasetAssembler(rng=rng, id_prefix="APP")
    dataset = assembler.assemble(
        legit_records=legit_records,
        fraud_records=fraud_records,
        expected_total=cfg.total_applications,
    )

    # Step 5: Export official PS-02 files + separate audit metadata
    paths = export_dataset(
        dataset=dataset,
        cfg=cfg,
        ring_summaries=ring_summaries,
        camo_stats=camo_stats,
        benign_promo_days=temporal_gen.benign_promo_days,
        output_dir=output_dir,
    )

    # Step 6: Validate output & compute graph/leakage/temporal diagnostics
    summary, report_text = validate_and_report(
        apps_path=paths["applications_csv"],
        labels_path=paths["labels_csv"],
        readme_path=paths["testcases_readme"],
        meta_path=paths["ring_metadata_json"],
        cfg=cfg,
    )

    if write_report:
        rp = Path(output_dir) / "generation_report.txt"
        rp.write_text(report_text, encoding="utf-8", newline="\n")
        paths["generation_report"] = str(rp)

    return paths, summary, report_text
