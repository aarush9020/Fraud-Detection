"""Dataset assembly engine: shuffles deterministically, assigns IDs, separates labels from features."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import OFFICIAL_APPS_COLUMNS, OFFICIAL_LABELS_COLUMNS
from .legitimate import InternalApplicationRecord


@dataclass
class AssembledDataset:
    """Cleanly separated public applications table, labels table, and internal audit frame."""

    applications_df: pd.DataFrame
    labels_df: pd.DataFrame
    audit_df: pd.DataFrame  # Internal only; never exported to applications.csv or labels.csv


class DatasetAssembler:
    """Merges legitimate and fraud records, shuffles before ID assignment (prevents ID leakage)."""

    def __init__(self, rng: np.random.Generator, id_prefix: str = "APP") -> None:
        self._rng = rng
        self._prefix = id_prefix

    def assemble(
        self,
        legit_records: List[InternalApplicationRecord],
        fraud_records: List[InternalApplicationRecord],
        expected_total: int,
    ) -> AssembledDataset:
        combined: List[InternalApplicationRecord] = list(legit_records) + list(fraud_records)
        if len(combined) != expected_total:
            raise ValueError(f"Expected {expected_total} records, got {len(combined)}")

        # Shuffle BEFORE assigning application_id so neither row order nor ID numbering leaks
        # class membership, ring grouping, or creation timestamps.
        perm = self._rng.permutation(len(combined))

        app_rows: List[dict] = []
        label_rows: List[dict] = []
        audit_rows: List[dict] = []

        for new_idx, old_idx in enumerate(perm, start=1):
            rec = combined[int(old_idx)]
            aid = f"{self._prefix}{new_idx:05d}"

            app_rows.append({
                "application_id": aid,
                "ts": rec.ts,
                "name": rec.name,
                "dob": rec.dob,
                "pin_code": rec.pin_code,
                "device_id": rec.device_id,
                "sim_hash": rec.sim_hash,
                "payout_account_hash": rec.payout_account_hash,
                "ifsc": rec.ifsc,
                "amount": int(rec.amount),
                "channel": rec.channel,
            })

            if rec.is_fraud == 1 and rec.ring_id is not None:
                label_rows.append({
                    "application_id": aid,
                    "ring_id": rec.ring_id,
                })

            audit_rows.append({
                "application_id": aid,
                "is_fraud": rec.is_fraud,
                "ring_id": rec.ring_id or "",
                "attack_family": rec.attack_family or "",
                "subtype": rec.subtype or "",
                "legit_pattern": rec.legit_pattern,
                "age": rec.age,
                "city": rec.city,
                "state": rec.state,
                "city_tier": rec.city_tier,
                "employment_type": rec.employment_type,
                "monthly_income": rec.monthly_income,
                "upi_id": rec.upi_id,
            })

        apps_df = pd.DataFrame(app_rows, columns=OFFICIAL_APPS_COLUMNS)
        labels_df = pd.DataFrame(label_rows, columns=OFFICIAL_LABELS_COLUMNS)
        # Sort labels deterministically by application_id for reproducible byte-identical CSVs
        labels_df = labels_df.sort_values("application_id", kind="mergesort").reset_index(drop=True)
        audit_df = pd.DataFrame(audit_rows)

        return AssembledDataset(
            applications_df=apps_df,
            labels_df=labels_df,
            audit_df=audit_df,
        )
