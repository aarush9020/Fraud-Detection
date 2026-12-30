"""Coordinated fraud-ring topology generator (5 attack families, strict 1-IFSC-per-account binding).

Key design invariants:
  - Every payout_account_hash is permanently bound to a single PIN-anchored IFSC.
  - Most rings keep payout & SIM degree <= 3 via chains/cycles/pods so degree cutoffs fail.
  - Select burst rings include zero-shared-entity lockstep members (CopyCatch-inspired).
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
        self._payout_ifsc_map: Dict[str, str] = {}

    def _next_key(self, ring_id: str) -> str:
        k = f"F_{ring_id}_{self._seq:05d}"
        self._seq += 1
        return k

    def _mint_payout(self, ring_id: str, pin_code: Optional[str] = None) -> Tuple[str, str]:
        if pin_code is not None:
            ifsc, _ = self._app.generate_ifsc_for_pin(pin_code, allow_migration=False)
        else:
            ifsc, _ = self._app.generate_ifsc()
        pid = self._em.create_entity("payout", origin="fraud_ring", owner_ring_id=ring_id, linked_ifsc=ifsc, linked_pin=pin_code)
        self._payout_ifsc_map[pid] = ifsc
        return pid, ifsc

    def _ifsc_for_payout(self, pay_id: str, fallback_pin: Optional[str] = None) -> str:
        if pay_id not in self._payout_ifsc_map:
            rec = self._em.get(pay_id)
            if rec.linked_ifsc:
                self._payout_ifsc_map[pay_id] = rec.linked_ifsc
            else:
                ifsc, _ = self._app.generate_ifsc_for_pin(fallback_pin, allow_migration=False) if fallback_pin else self._app.generate_ifsc()
                rec.linked_ifsc = ifsc
                self._payout_ifsc_map[pay_id] = ifsc
        return self._payout_ifsc_map[pay_id]

    def _make_templates(self, anchor_city: dict, n_templates: int = 3) -> List[Tuple[str, str]]:
        return [(p.name, p.dob) for p in [self._app.generate(preferred_city=anchor_city, allow_common_pool=False) for _ in range(n_templates)]]

    def _build_profile(
        self,
        camo: float,
        anchor_city: Optional[dict],
        city_conc: float,
        base_identities: Optional[List[Tuple[str, str]]] = None,
        mutation_rate: float = 0.0,
        ifsc_override: Optional[str] = None,
        channel_override: Optional[str] = None,
        pin_override: Optional[str] = None,
        member_idx: int = 0,
    ) -> LatentApplicant:
        use_city = anchor_city if (anchor_city is not None and self._rng.random() < city_conc) else None
        non_camo = 1.0 - camo
        age_ov = int(self._rng.integers(21, 31)) if self._rng.random() < non_camo * 0.40 else None
        amt_boost = float(self._rng.uniform(1.05, 1.30)) if age_ov is not None else 1.0

        prof = self._app.generate(
            preferred_city=use_city,
            age_override=age_ov,
            ifsc_override=ifsc_override,
            channel_override=channel_override,
            amount_boost=amt_boost,
            pin_override=pin_override,
        )
        if base_identities and self._rng.random() < mutation_rate:
            b_name, b_dob = base_identities[member_idx % len(base_identities)]
            prof.name, prof.dob = self._app.mutate_identity(b_name, b_dob)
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
        prof.ifsc = self._ifsc_for_payout(pay_id, fallback_pin=prof.pin_code)
        tk = self._next_key(spec.ring_id)
        self._em.register_usage(tk, "device", dev_id)
        self._em.register_usage(tk, "sim", sim_id)
        self._em.register_usage(tk, "payout", pay_id)
        return InternalApplicationRecord(
            temp_key=tk, ts=ts_iso, name=prof.name, dob=prof.dob, pin_code=prof.pin_code,
            device_id=dev_id, sim_hash=sim_id, payout_account_hash=pay_id,
            ifsc=prof.ifsc, amount=prof.amount, channel=prof.channel,
            is_fraud=1, ring_id=spec.ring_id, attack_family=spec.attack_family,
            subtype=spec.subtype, legit_pattern="fraud_ring", age=prof.age,
            city=prof.city, state=prof.state, city_tier=prof.city_tier,
            employment_type=prof.employment_type, monthly_income=prof.monthly_income,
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
            elif spec.attack_family == "identity_camouflage":
                recs = self._gen_identity_camouflage(spec)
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
                "hidden_lockstep_count": spec.hidden_lockstep_count,
                "camouflage": spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength,
                "relation_camo_rate": spec.relation_camo_rate if spec.relation_camo_rate is not None else self._cfg.relation_camouflage_rate,
                "description": spec.description,
            })
        return all_records, ring_summaries

    def _gen_shared_payout(self, spec: RingSpec) -> List[InternalApplicationRecord]:
        camo = spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength
        timestamps = self._temp.sample_ring_timestamps(spec.size, spec.temporal_profile)
        anchor_city = self._app.sample_city()
        shared_pin = self._app.sample_pin_for_city(anchor_city)
        templates = self._make_templates(anchor_city, 3)

        n_pays = max(1, spec.shared_payout_count)
        payout_pool = [self._mint_payout(spec.ring_id, pin_code=shared_pin)[0] for _ in range(n_pays)]

        # Low-degree staggered chain: each payout account used by <= 3 apps, linked by shared devices (<= 3)
        recs: List[InternalApplicationRecord] = []
        if spec.subtype in ("low_degree_payout_chain", "low_and_slow_tri_account"):
            dev_bridges = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_pays)]
            for i in range(spec.size):
                pay_id = payout_pool[i // 3 % n_pays]
                # Stagger device bridge across consecutive payout pods (keeps both payout & device deg <= 3)
                dev_id = dev_bridges[(i + 1) // 3 % n_pays] if (i % 3 == 2) else self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id)
                sim_id = self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id)
                prof = self._build_profile(
                    camo, anchor_city, spec.city_concentration,
                    base_identities=templates, mutation_rate=spec.identity_mutation_rate,
                    ifsc_override=self._ifsc_for_payout(pay_id), pin_override=shared_pin, member_idx=i,
                )
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))
        else:
            # compact_mule_funnel: 3 mule accounts bridged by 2 shared devices
            bridge_devs = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(max(1, n_pays - 1))]
            for i in range(spec.size):
                pay_id = payout_pool[i % n_pays]
                if i < 2 * len(bridge_devs):
                    dev_id = bridge_devs[i // 2]
                else:
                    dev_id = self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id)
                sim_id = self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id)
                prof = self._build_profile(
                    camo, anchor_city, spec.city_concentration,
                    base_identities=templates, mutation_rate=spec.identity_mutation_rate,
                    ifsc_override=self._ifsc_for_payout(pay_id), member_idx=i,
                )
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))
        return recs

    def _gen_device_sim_farm(self, spec: RingSpec) -> List[InternalApplicationRecord]:
        camo = spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength
        timestamps = self._temp.sample_ring_timestamps(spec.size, spec.temporal_profile)
        anchor_city = self._app.sample_city()
        shared_pin = self._app.sample_pin_for_city(anchor_city)
        templates = self._make_templates(anchor_city, 3)

        recs: List[InternalApplicationRecord] = []
        if spec.subtype == "low_degree_sim_chain":
            # Both device degree and SIM degree strictly <= 3 in a staggered relay chain
            n_pods = max(2, (spec.size + 2) // 3)
            devs = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_pods)]
            sims = [self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_pods)]
            for i in range(spec.size):
                dev_id = devs[(i // 3) % n_pods]
                sim_id = sims[((i + 2) // 3) % n_pods]
                pay_id, ifsc_ov = self._mint_payout(spec.ring_id, pin_code=shared_pin)
                prof = self._build_profile(
                    camo, anchor_city, spec.city_concentration,
                    base_identities=templates, mutation_rate=spec.identity_mutation_rate,
                    ifsc_override=ifsc_ov, pin_override=shared_pin, member_idx=i,
                )
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))
        elif spec.subtype == "rotating_phone_pool":
            # Each phone serves three consecutive applicants, so no phone is busier than a family phone
            devs = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id)
                    for _ in range(max(3, spec.shared_device_count))]
            for i in range(spec.size):
                sim_id = self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id)
                pay_id, ifsc_ov = self._mint_payout(spec.ring_id, pin_code=shared_pin)
                prof = self._build_profile(
                    camo, anchor_city, spec.city_concentration,
                    base_identities=templates, mutation_rate=spec.identity_mutation_rate,
                    ifsc_override=ifsc_ov, pin_override=shared_pin, member_idx=i,
                )
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]),
                                              devs[(i // 3) % len(devs)], sim_id, pay_id))
        elif spec.subtype == "small_sim_ring":
            n_sims = max(2, spec.shared_sim_count)
            sims = [self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_sims)]
            for i in range(spec.size):
                dev_id = self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id)
                sim_id = sims[i % n_sims]
                pay_id, ifsc_ov = self._mint_payout(spec.ring_id, pin_code=shared_pin)
                prof = self._build_profile(
                    camo, anchor_city, spec.city_concentration,
                    base_identities=templates, mutation_rate=spec.identity_mutation_rate,
                    ifsc_override=ifsc_ov, pin_override=shared_pin, member_idx=i,
                )
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))
        else:
            # single_device_fresh_sims: 2 bridged farm handsets
            n_devs = max(1, spec.shared_device_count)
            devs = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_devs)]
            bridge_sim = self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id)
            for i in range(spec.size):
                dev_id = devs[i % n_devs]
                sim_id = bridge_sim if i < 2 else self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id)
                pay_id, ifsc_ov = self._mint_payout(spec.ring_id, pin_code=shared_pin)
                prof = self._build_profile(
                    camo, anchor_city, spec.city_concentration,
                    base_identities=templates, mutation_rate=spec.identity_mutation_rate,
                    ifsc_override=ifsc_ov, member_idx=i,
                )
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))
        return recs

    def _gen_temporal_burst(self, spec: RingSpec) -> List[InternalApplicationRecord]:
        """HoloScope spike-and-drop & multi-peak rings with hidden zero-entity lockstep members."""
        camo = spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength
        timestamps = self._temp.sample_ring_timestamps(spec.size, spec.temporal_profile)
        anchor_city = self._app.sample_city()
        shared_pin = self._app.sample_pin_for_city(anchor_city)
        templates = self._make_templates(anchor_city, 3)

        n_hidden = min(spec.hidden_lockstep_count, spec.size // 3)
        n_linked = spec.size - n_hidden
        n_pods = max(2, (n_linked + 2) // 3)
        devs = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_pods)]
        sims = [self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_pods)]

        recs: List[InternalApplicationRecord] = []
        for i in range(spec.size):
            if i < n_linked:
                dev_id = devs[(i // 3) % n_pods]
                sim_id = sims[((i + 2) // 3) % n_pods]
                pay_id, ifsc_ov = self._mint_payout(spec.ring_id, pin_code=shared_pin)
            else:
                # CopyCatch-inspired hidden member: ZERO exact shared entities; linked only by lockstep time + PIN + fuzzy identity
                dev_id = self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id)
                sim_id = self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id)
                pay_id, ifsc_ov = self._mint_payout(spec.ring_id, pin_code=shared_pin)
            prof = self._build_profile(
                camo, anchor_city, 1.0 if i >= n_linked else spec.city_concentration,
                base_identities=templates,
                mutation_rate=1.0 if i >= n_linked else spec.identity_mutation_rate,
                ifsc_override=ifsc_ov, pin_override=shared_pin, member_idx=i,
            )
            recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))
        return recs

    def _gen_aml_inspired(self, spec: RingSpec) -> List[InternalApplicationRecord]:
        camo = spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength
        timestamps = self._temp.sample_ring_timestamps(spec.size, spec.temporal_profile)
        anchor_city = self._app.sample_city()
        shared_pin = self._app.sample_pin_for_city(anchor_city)
        recs: List[InternalApplicationRecord] = []

        if spec.subtype == "cyclic_entity_chain":
            # Closed loop: every shared entity has degree STRICTLY 2 (zero degree shortcut!)
            edge_types = ["device", "sim", "payout"]
            shared_edges: List[Tuple[str, str]] = []
            for i in range(spec.size):
                if i == spec.size - 1 and spec.size >= 3:
                    forbidden = {shared_edges[0][0], shared_edges[-1][0]}
                    et = next(t for t in edge_types if t not in forbidden)
                else:
                    et = edge_types[i % 3]
                eid = self._mint_payout(spec.ring_id, pin_code=shared_pin)[0] if et == "payout" else self._em.create_entity(et, origin="fraud_ring", owner_ring_id=spec.ring_id)
                shared_edges.append((et, eid))

            for i in range(spec.size):
                et_prev, eid_prev = shared_edges[(i - 1) % spec.size]
                et_next, eid_next = shared_edges[i]
                assigned: Dict[str, str] = {et_prev: eid_prev, et_next: eid_next}
                for et in edge_types:
                    if et not in assigned:
                        assigned[et] = self._mint_payout(spec.ring_id)[0] if et == "payout" else self._em.create_entity(et, origin="fraud_ring", owner_ring_id=spec.ring_id)
                prof = self._build_profile(camo, anchor_city, spec.city_concentration, ifsc_override=self._ifsc_for_payout(assigned["payout"]))
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), assigned["device"], assigned["sim"], assigned["payout"]))
        else:
            # scatter_gather_low_deg: staggered 3-layer chain keeping every entity degree <= 3
            n_pods = max(2, (spec.size + 2) // 3)
            devs = [self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_pods)]
            sims = [self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id) for _ in range(n_pods)]
            pays = [self._mint_payout(spec.ring_id, pin_code=shared_pin)[0] for _ in range(n_pods)]
            for i in range(spec.size):
                dev_id = devs[(i // 3) % n_pods]
                sim_id = sims[((i + 1) // 3) % n_pods]
                pay_id = pays[((i + 2) // 3) % n_pods]
                prof = self._build_profile(camo, anchor_city, spec.city_concentration, ifsc_override=self._ifsc_for_payout(pay_id))
                recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))
        return recs

    def _gen_identity_camouflage(self, spec: RingSpec) -> List[InternalApplicationRecord]:
        """Zero exact ID reuse: all members hidden from exact-ID graphs; linked by fuzzy name/DOB + PIN + burst.

        The pin_hopping_identity subtype also changes PIN every time, leaving only name, birth date and timing.
        """
        hop = spec.subtype == "pin_hopping_identity"
        camo = spec.camouflage_override if spec.camouflage_override is not None else self._cfg.feature_camouflage_strength
        timestamps = self._temp.sample_ring_timestamps(spec.size, spec.temporal_profile)
        anchor_city = self._app.sample_city()
        shared_pin = self._app.sample_pin_for_city(anchor_city)
        templates = self._make_templates(anchor_city, 1 if hop else 3)

        recs: List[InternalApplicationRecord] = []
        for i in range(spec.size):
            dev_id = self._em.create_entity("device", origin="fraud_ring", owner_ring_id=spec.ring_id)
            sim_id = self._em.create_entity("sim", origin="fraud_ring", owner_ring_id=spec.ring_id)
            pin = self._app.sample_pin_for_city(self._app.sample_city()) if hop else shared_pin
            pay_id, ifsc_ov = self._mint_payout(spec.ring_id, pin_code=pin)
            prof = self._build_profile(
                camo, anchor_city, 1.0,
                base_identities=templates, mutation_rate=1.0,
                ifsc_override=ifsc_ov, pin_override=pin, member_idx=i,
            )
            recs.append(self._emit_record(spec, prof, self._temp.format_ts(timestamps[i]), dev_id, sim_id, pay_id))
        return recs
