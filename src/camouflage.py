"""Fraud camouflage and adversarial variation engine (FRAUDAR & CARE-GNN inspired).

Applies:
  1. Partial coordination (dropping a bounded share of internal links without breaking ring integrity).
  2. Relation camouflage (connecting select fraud ring members to benign shared kiosk/household hubs,
     creating heterogeneous neighborhoods & non-pure entities).
  3. Subtle feature blending toward legitimate population statistics.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np

from .applicant import SyntheticApplicantGenerator
from .config import GeneratorConfig, RingSpec
from .entities import EntityManager
from .legitimate import InternalApplicationRecord


class CamouflageEngine:
    """Introduces controlled relational and attribute camouflage on generated fraud rings."""

    def __init__(
        self,
        rng: np.random.Generator,
        cfg: GeneratorConfig,
        applicant_gen: SyntheticApplicantGenerator,
        entity_mgr: EntityManager,
    ) -> None:
        self._rng = rng
        self._cfg = cfg
        self._app = applicant_gen
        self._em = entity_mgr

    def apply(
        self,
        legit_records: List[InternalApplicationRecord],
        fraud_records: List[InternalApplicationRecord],
        kiosk_device_ids: List[str],
        household_payout_ids: List[str],
        shared_sim_ids: List[str] | None = None,
    ) -> dict:
        stats = {
            "partial_links_dropped": 0,
            "relation_camo_kiosk_links": 0,
            "relation_camo_legit_sim_links": 0,
            "relation_camo_legit_payout_links": 0,
            "feature_camo_replacements": 0,
        }

        ring_specs: Dict[str, RingSpec] = {r.ring_id: r for r in self._cfg.rings}
        by_ring: Dict[str, List[InternalApplicationRecord]] = defaultdict(list)
        for rec in fraud_records:
            if rec.ring_id is not None:
                by_ring[rec.ring_id].append(rec)

        legit_amounts = np.array([r.amount for r in legit_records], dtype=int)
        legit_pins = [r.pin_code for r in legit_records]
        legit_channels = [r.channel for r in legit_records]

        for ring_id, members in by_ring.items():
            spec = ring_specs[ring_id]
            camo = spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength
            rel_camo_rate = spec.relation_camo_rate if spec.relation_camo_rate is not None else self._cfg.relation_camouflage_rate

            # Count internal degree of each entity inside the ring BEFORE dropping anything
            dev_cnt = Counter(m.device_id for m in members)
            sim_cnt = Counter(m.sim_hash for m in members)
            pay_cnt = Counter(m.payout_account_hash for m in members)

            # 1. Partial coordination (never touch exact cyclic chains so loop stays closed)
            if spec.partial_drop_rate > 0 and spec.subtype not in ("cyclic_entity_chain", "bridged_twin_clusters"):
                for m in members:
                    # Only replace a shared entity if member STILL retains at least one other shared link
                    shared_flags = [
                        ("device", dev_cnt[m.device_id] >= 2),
                        ("sim", sim_cnt[m.sim_hash] >= 2),
                        ("payout", pay_cnt[m.payout_account_hash] >= 2),
                    ]
                    n_shared = sum(1 for _, fl in shared_flags if fl)
                    if n_shared >= 2 and self._rng.random() < spec.partial_drop_rate:
                        # Prefer dropping a weaker/secondary relation so the primary signature remains
                        candidates = [et for et, fl in shared_flags if fl]
                        drop_et = candidates[int(self._rng.integers(0, len(candidates)))]
                        if drop_et == "device" and dev_cnt[m.device_id] > 2:
                            new_id = self._em.create_entity("device", origin="fraud_ring", owner_ring_id=ring_id)
                            dev_cnt[m.device_id] -= 1
                            m.device_id = new_id
                            self._em.register_usage(m.temp_key, "device", new_id)
                            stats["partial_links_dropped"] += 1
                        elif drop_et == "sim" and sim_cnt[m.sim_hash] > 2:
                            new_id = self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=ring_id)
                            sim_cnt[m.sim_hash] -= 1
                            m.sim_hash = new_id
                            self._em.register_usage(m.temp_key, "sim", new_id)
                            stats["partial_links_dropped"] += 1
                        elif drop_et == "payout" and pay_cnt[m.payout_account_hash] > 2:
                            new_ifsc, _ = self._app.generate_ifsc_for_pin(m.pin_code, allow_migration=False)
                            new_id = self._em.create_entity("payout", origin="fraud_ring", owner_ring_id=ring_id, linked_ifsc=new_ifsc)
                            pay_cnt[m.payout_account_hash] -= 1
                            m.payout_account_hash = new_id
                            m.ifsc = new_ifsc
                            self._em.register_usage(m.temp_key, "payout", new_id)
                            stats["partial_links_dropped"] += 1

            # 2. Relation camouflage (FRAUDAR-inspired):
            # Attach a small fraction of fraud members' UNUSED/NON-RING entity slot to a benign kiosk device
            # or (rarely) to a shared household/public payout hub, so fraud nodes mingle with benign nodes.
            if kiosk_device_ids and rel_camo_rate > 0:
                for m in members:
                    # Only swap device_id if it's currently a singleton inside the ring (preserves core topology!)
                    if dev_cnt[m.device_id] == 1 and self._rng.random() < rel_camo_rate:
                        chosen_kiosk = kiosk_device_ids[int(self._rng.integers(0, len(kiosk_device_ids)))]
                        kiosk_rec = self._em.get(chosen_kiosk)
                        dev_cnt[m.device_id] -= 1
                        m.device_id = chosen_kiosk
                        dev_cnt[chosen_kiosk] += 1
                        if kiosk_rec.linked_pin:
                            m.pin_code = kiosk_rec.linked_pin
                        m.channel = "web"
                        self._em.register_usage(m.temp_key, "device", chosen_kiosk)
                        stats["relation_camo_kiosk_links"] += 1

            # Mild recycled/shared SIM collision (e.g., telecom number recycling / shared hotspot SIM)
            if shared_sim_ids and rel_camo_rate > 0:
                for m in members:
                    if sim_cnt[m.sim_hash] == 1 and self._rng.random() < (rel_camo_rate * 0.28):
                        chosen_sim = shared_sim_ids[int(self._rng.integers(0, len(shared_sim_ids)))]
                        sim_cnt[m.sim_hash] -= 1
                        m.sim_hash = chosen_sim
                        sim_cnt[chosen_sim] += 1
                        self._em.register_usage(m.temp_key, "sim", chosen_sim)
                        stats["relation_camo_legit_sim_links"] += 1

            # Also a small chance for a singleton payout member (e.g., device farm mule) to collide with
            # a benign household-style payout node (creates mixed payout entities without breaking core ring)
            if household_payout_ids and rel_camo_rate > 0:
                for m in members:
                    if pay_cnt[m.payout_account_hash] == 1 and self._rng.random() < (rel_camo_rate * 0.25):
                        chosen_pay = household_payout_ids[int(self._rng.integers(0, len(household_payout_ids)))]
                        pay_cnt[m.payout_account_hash] -= 1
                        m.payout_account_hash = chosen_pay
                        pay_cnt[chosen_pay] += 1
                        pay_rec = self._em.get(chosen_pay)
                        if pay_rec.linked_ifsc:
                            m.ifsc = pay_rec.linked_ifsc
                        self._em.register_usage(m.temp_key, "payout", chosen_pay)
                        stats["relation_camo_legit_payout_links"] += 1

            # 3. Feature camouflage (CARE-GNN-inspired):
            # Pull a fraction of tabular attributes toward the legitimate marginal distributions
            if camo > 0 and len(legit_amounts) > 0:
                for m in members:
                    if self._rng.random() < (camo * 0.45):
                        # Blend amount toward empirical legit sample
                        sample_amt = int(legit_amounts[int(self._rng.integers(0, len(legit_amounts)))])
                        m.amount = int(
                            np.clip(sample_amt, self._cfg.min_amount, self._cfg.max_amount)
                        )
                        stats["feature_camo_replacements"] += 1
                    if m.device_id not in kiosk_device_ids and self._rng.random() < (camo * 0.25):
                        m.channel = legit_channels[int(self._rng.integers(0, len(legit_channels)))]
                    if (
                        spec.attack_family != "identity_camouflage"
                        and spec.hidden_lockstep_count == 0
                        and self._rng.random() < (camo * 0.15)
                        and dev_cnt[m.device_id] <= 2
                    ):
                        m.pin_code = legit_pins[int(self._rng.integers(0, len(legit_pins)))]

        return stats
