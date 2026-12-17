"""Coordinated fraud-ring topology generator (4 attack families, structurally varied rings).

Important methodological note (see docs/research_notes.md):
AMLSim patterns (fan-in, scatter-gather, cycle, gather-scatter) are adapted strictly as
application-to-entity bipartite topology templates. No synthetic transaction logs are fabricated
because the official PS-02 schema does not include transactions.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .applicant import LatentApplicant, SyntheticApplicantGenerator
from .config import GeneratorConfig, RingSpec
from .entities import EntityManager
from .legitimate import InternalApplicationRecord
from .temporal import TemporalGenerator


class FraudRingGenerator:
    """Generates coordinated fraud rings first, then emits applications wired to shared entities."""

    def __init__(
        self,
        rng: np.random.Generator,
        cfg: GeneratorConfig,
        applicant_gen: SyntheticApplicantGenerator,
        entity_mgr: EntityManager,
        temporal_gen: TemporalGenerator,
    ) -> None:
        self._rng = rng
        self._cfg = cfg
        self._app = applicant_gen
        self._em = entity_mgr
        self._temp = temporal_gen
        self._seq = 0

    def _next_key(self, ring_id: str) -> str:
        k = f"F_{ring_id}_{self._seq:05d}"
        self._seq += 1
        return k

    def _choose_city_pool(self, city_concentration: float) -> Optional[dict]:
        """With probability city_concentration, anchor the ring member in a primary hub city."""
        return self._app.sample_city() if city_concentration > 0 else None

    def _build_profile(
        self,
        camo: float,
        anchor_city: Optional[dict],
        city_conc: float,
        base_identity: Optional[Tuple[str, str]] = None,
        mutation_rate: float = 0.0,
        ifsc_override: Optional[str] = None,
        channel_override: Optional[str] = None,
    ) -> LatentApplicant:
        use_city = anchor_city if (anchor_city is not None and self._rng.random() < city_conc) else None
        # At low camouflage, rings lean slightly younger and slightly higher loan-ticket ratio.
        # At high camouflage (default ~0.72), profiles strongly overlap the legitimate distribution.
        non_camo = 1.0 - camo
        if self._rng.random() < non_camo * 0.55:
            age_ov = int(self._rng.integers(21, 31))
            amt_boost = float(self._rng.uniform(1.10, 1.45))
        else:
            age_ov = None
            amt_boost = 1.0

        prof = self._app.generate(
            preferred_city=use_city,
            age_override=age_ov,
            ifsc_override=ifsc_override,
            channel_override=channel_override,
            amount_boost=amt_boost,
        )
        if base_identity is not None and self._rng.random() < mutation_rate:
            prof.name, prof.dob = self._app.mutate_identity(base_identity[0], base_identity[1])
        return prof

    def _emit_record(
        self,
        spec: RingSpec,
        prof: LatentApplicant,
        ts_iso: str,
        dev_id: str,
        sim_id: str,
        pay_id: str,
    ) -> InternalApplicationRecord:
        tk = self._next_key(spec.ring_id)
        self._em.register_usage(tk, "device", dev_id)
        self._em.register_usage(tk, "sim", sim_id)
        self._em.register_usage(tk, "payout", pay_id)
        return InternalApplicationRecord(
            temp_key=tk,
            ts=ts_iso,
            name=prof.name,
            dob=prof.dob,
            pin_code=prof.pin_code,
            device_id=dev_id,
            sim_hash=sim_id,
            payout_account_hash=pay_id,
            ifsc=prof.ifsc,
            amount=prof.amount,
            channel=prof.channel,
            is_fraud=1,
            ring_id=spec.ring_id,
            attack_family=spec.attack_family,
            subtype=spec.subtype,
            legit_pattern="fraud_ring",
            age=prof.age,
            city=prof.city,
            state=prof.state,
            city_tier=prof.city_tier,
            employment_type=prof.employment_type,
            monthly_income=prof.monthly_income,
            upi_id=prof.upi_id,
        )

    def generate_all(self) -> Tuple[List[InternalApplicationRecord], List[dict]]:
        all_records: List[InternalApplicationRecord] = []
        ring_summaries: List[dict] = []

        for spec in self._cfg.rings:
            if spec.attack_family == "shared_payout_account":
                recs = self._gen_shared_payout(spec)
            elif spec.attack_family == "device_sim_farm":
                recs = self._gen_device_sim_farm(spec)
            elif spec.attack_family == "temporal_coordinated_burst":
                recs = self._gen_temporal_burst(spec)
            elif spec.attack_family == "multi_relational_aml_inspired":
                recs = self._gen_aml_inspired(spec)
            else:
                raise ValueError(f"Unsupported attack family: {spec.attack_family}")

            all_records.extend(recs)
            ring_summaries.append({
                "ring_id": spec.ring_id,
                "attack_family": spec.attack_family,
                "subtype": spec.subtype,
                "configured_size": spec.size,
                "actual_size": len(recs),
                "temporal_profile": spec.temporal_profile,
                "camouflage": spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength,
                "relation_camo_rate": spec.relation_camo_rate if spec.relation_camo_rate is not None else self._cfg.relation_camouflage_rate,
                "description": spec.description,
            })

        return all_records, ring_summaries

    def _gen_shared_payout(self, spec: RingSpec) -> List[InternalApplicationRecord]:
        """Attack family 1: Multiple applicants funneling into shared mule payout account(s)."""
        camo = spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength
        timestamps = self._temp.sample_ring_timestamps(spec.size, spec.temporal_profile)
        anchor_city = self._app.sample_city()

        # Mint mule payout account pool, each anchored to one consistent IFSC
        payout_pool = []
        payout_ifscs = {}
        for _ in range(max(1, spec.shared_payout_count)):
            ifsc, _ = self._app.generate_ifsc()
            pid = self._em.create_entity("payout", origin="fraud_ring", owner_ring_id=spec.ring_id, linked_ifsc=ifsc)
            payout_pool.append(pid)
            payout_ifscs[pid] = ifsc

        # Optional partial device/SIM reuse pool inside the ring
        n_devs = max(1, min(spec.size, spec.shared_device_count))
        n_sims = max(1, min(spec.size, spec.shared_sim_count))
        dev_pool = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_devs)]
        sim_pool = [self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_sims)]

        # Create mild identity seed for subtle mutations if enabled
        seed_prof = self._app.generate(preferred_city=anchor_city)
        base_id = (seed_prof.name, seed_prof.dob)

        recs: List[InternalApplicationRecord] = []
        for i in range(spec.size):
            # Guarantee every payout account is shared across at least 2 members (modulo round-robin)
            pay_id = payout_pool[i % len(payout_pool)]
            dev_id = dev_pool[i % len(dev_pool)]
            sim_id = sim_pool[i % len(sim_pool)]
            # Keep IFSC usually consistent with the shared payout account, occasional synthetic discrepancy
            ifsc_ov = payout_ifscs[pay_id] if self._rng.random() < 0.86 else None
            prof = self._build_profile(
                camo=camo,
                anchor_city=anchor_city,
                city_conc=spec.city_concentration,
                base_identity=base_id,
                mutation_rate=spec.identity_mutation_rate,
                ifsc_override=ifsc_ov,
            )
            recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))

        # Bridge payout pools when >1 mule account by ensuring a couple of apps share a device/SIM across pools
        if len(payout_pool) > 1 and spec.size >= 4:
            bridge_dev = self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id)
            recs[0].device_id = bridge_dev
            recs[1].device_id = bridge_dev
            self._em.register_usage(recs[0].temp_key, "device", bridge_dev)
            self._em.register_usage(recs[1].temp_key, "device", bridge_dev)

        return recs

    def _gen_device_sim_farm(self, spec: RingSpec) -> List[InternalApplicationRecord]:
        """Attack family 2: Device-farm, SIM-box rotation, or overlapping device+SIM matrix."""
        camo = spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength
        timestamps = self._temp.sample_ring_timestamps(spec.size, spec.temporal_profile)
        anchor_city = self._app.sample_city()

        n_devs = max(1, min(spec.size, spec.shared_device_count))
        n_sims = max(1, min(spec.size, spec.shared_sim_count))
        n_pays = max(1, min(spec.size, spec.shared_payout_count))

        dev_pool = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_devs)]
        sim_pool = [self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_sims)]
        pay_pool = []
        pay_ifscs = {}
        for _ in range(n_pays):
            ifsc, _ = self._app.generate_ifsc()
            pid = self._em.create_entity("payout", origin="fraud_ring", owner_ring_id=spec.ring_id, linked_ifsc=ifsc)
            pay_pool.append(pid)
            pay_ifscs[pid] = ifsc

        seed_prof = self._app.generate(preferred_city=anchor_city)
        base_id = (seed_prof.name, seed_prof.dob)

        # Device farms run heavily on android (or slight mix under camouflage)
        recs: List[InternalApplicationRecord] = []
        for i in range(spec.size):
            # Offset indexing creates overlapping non-identical device/SIM pairings (partial overlap!)
            dev_id = dev_pool[i % len(dev_pool)]
            sim_id = sim_pool[(i + (i // max(1, len(dev_pool)))) % len(sim_pool)]
            pay_id = pay_pool[i % len(pay_pool)]

            ch_ov = None
            if spec.subtype == "single_device_fresh_sims" and self._rng.random() < (0.85 - 0.35 * camo):
                ch_ov = "android"

            ifsc_ov = pay_ifscs[pay_id] if (n_pays < spec.size and self._rng.random() < 0.85) else None
            prof = self._build_profile(
                camo=camo,
                anchor_city=anchor_city,
                city_conc=spec.city_concentration,
                base_identity=base_id,
                mutation_rate=spec.identity_mutation_rate,
                ifsc_override=ifsc_ov,
                channel_override=ch_ov,
            )
            recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))

        return recs

    def _gen_temporal_burst(self, spec: RingSpec) -> List[InternalApplicationRecord]:
        """Attack family 3: HoloScope-inspired multi-peak or bridged temporal burst rings."""
        camo = spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength
        timestamps = self._temp.sample_ring_timestamps(spec.size, spec.temporal_profile)
        anchor_city = self._app.sample_city()

        recs: List[InternalApplicationRecord] = []
        if spec.subtype == "bridged_twin_clusters":
            # Two tight sub-clusters sharing a bridge device/payout
            split = spec.size // 2
            bridge_pay = self._em.create_entity("payout", origin="fraud_ring", owner_ring_id=spec.ring_id)
            bridge_ifsc, _ = self._app.generate_ifsc()
            dev_a = self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id)
            dev_b = self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id)
            pay_a = self._em.create_entity("payout", origin="fraud_ring", owner_ring_id=spec.ring_id)
            pay_b = self._em.create_entity("payout", origin="fraud_ring", owner_ring_id=spec.ring_id)
            ifsc_a, _ = self._app.generate_ifsc()
            ifsc_b, _ = self._app.generate_ifsc()

            for i in range(spec.size):
                in_a = i < split
                dev_id = dev_a if in_a else dev_b
                sim_id = self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id)
                if i in (split - 1, split):
                    pay_id, ifsc_ov = bridge_pay, bridge_ifsc
                else:
                    pay_id, ifsc_ov = (pay_a, ifsc_a) if in_a else (pay_b, ifsc_b)
                prof = self._build_profile(camo, anchor_city, spec.city_concentration, ifsc_override=ifsc_ov)
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))
        else:
            # Multi-peak waves with sparse cross-wave overlap (shared entity bridges across waves)
            n_devs = max(2, spec.shared_device_count)
            n_sims = max(2, spec.shared_sim_count)
            n_pays = max(2, spec.shared_payout_count)
            dev_pool = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_devs)]
            sim_pool = [self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_sims)]
            pay_pool = [self._em.create_entity("payout", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_pays)]
            for i in range(spec.size):
                # Rotate offsets across time-sorted indices so wave 1, 2, 3 link via sparse bridges
                dev_id = dev_pool[i % n_devs]
                sim_id = sim_pool[(i * 2) % n_sims]
                pay_id = pay_pool[(i * 3) % n_pays]
                prof = self._build_profile(camo, anchor_city, spec.city_concentration)
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))
        return recs

    def _gen_aml_inspired(self, spec: RingSpec) -> List[InternalApplicationRecord]:
        """Attack family 4: AMLSim graph topologies mapped onto application-to-entity relationships."""
        camo = spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength
        timestamps = self._temp.sample_ring_timestamps(spec.size, spec.temporal_profile)
        anchor_city = self._app.sample_city()
        recs: List[InternalApplicationRecord] = []

        if spec.subtype == "cyclic_entity_chain":
            # Closed loop: app[i] shares one entity with app[i-1] and another with app[i+1].
            # Cycles through device -> sim -> payout -> device ... so max degree inside ring is strictly 2!
            edge_types = ["device", "sim", "payout"]
            shared_edges: List[Tuple[str, str]] = []
            for i in range(spec.size):
                if i == spec.size - 1:
                    # Ensure closing edge differs from BOTH edge 0 and edge size-2
                    forbidden = {shared_edges[0][0], shared_edges[-1][0]}
                    et = next(t for t in edge_types if t not in forbidden)
                else:
                    et = edge_types[i % 3]
                eid = self._em.create_entity(et, origin="fraud_ring", owner_ring_id=spec.ring_id)
                shared_edges.append((et, eid))

            for i in range(spec.size):
                et_prev, eid_prev = shared_edges[(i - 1) % spec.size]
                et_next, eid_next = shared_edges[i]
                assigned: Dict[str, str] = {}
                assigned[et_prev] = eid_prev
                assigned[et_next] = eid_next
                for et in edge_types:
                    if et not in assigned:
                        assigned[et] = self._em.create_entity(et, origin="fraud_ring", owner_ring_id=spec.ring_id)
                prof = self._build_profile(camo, anchor_city, spec.city_concentration)
                recs.append(
                    self._emit_record(
                        spec,
                        prof,
                        self._temp.format_ts(timestamps[i]),
                        assigned["device"],
                        assigned["sim"],
                        assigned["payout"],
                    )
                )

        elif spec.subtype == "scatter_gather_projection":
            # Layer 1 (scatter): few seed devices -> intermediate SIM pool
            # Layer 2 (gather): intermediate SIM pool -> 1-2 destination payout hubs
            n_seeds = max(2, spec.shared_device_count)
            n_mid = max(3, spec.shared_sim_count)
            n_sinks = max(1, spec.shared_payout_count)
            seed_devs = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_seeds)]
            mid_sims = [self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_mid)]
            sink_pays = [self._em.create_entity("payout", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_sinks)]
            sink_ifscs = {p: self._app.generate_ifsc()[0] for p in sink_pays}

            for i in range(spec.size):
                dev_id = seed_devs[i % n_seeds]
                sim_id = mid_sims[(i + i // n_seeds) % n_mid]
                pay_id = sink_pays[(i // max(1, n_mid // n_sinks)) % n_sinks]
                prof = self._build_profile(
                    camo, anchor_city, spec.city_concentration,
                    ifsc_override=sink_ifscs[pay_id] if self._rng.random() < 0.80 else None,
                )
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))

        else:
            # gather_scatter_bipartite: multiple seed SIMs -> shared intermediary payouts -> scattered devices
            n_sims = max(2, spec.shared_sim_count)
            n_pays = max(2, spec.shared_payout_count)
            n_devs = max(3, spec.shared_device_count)
            sim_pool = [self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_sims)]
            pay_pool = [self._em.create_entity("payout", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_pays)]
            dev_pool = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_devs)]

            for i in range(spec.size):
                # Stacked bipartite pairings connecting (sim_a, pay_b) and (pay_b, dev_c)
                sim_id = sim_pool[i % n_sims]
                pay_id = pay_pool[(i + (i // n_sims)) % n_pays]
                dev_id = dev_pool[(i * 2 + 1) % n_devs]
                prof = self._build_profile(camo, anchor_city, spec.city_concentration)
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))

        return recs
