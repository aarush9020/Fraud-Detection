"""Legitimate loan application generator with realistic household, kiosk, and repeat-borrower sharing."""
from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
from typing import Dict, List, Optional

import numpy as np

from .applicant import LatentApplicant, SyntheticApplicantGenerator
from .config import GeneratorConfig
from .entities import EntityManager
from .temporal import TemporalGenerator


@dataclass
class InternalApplicationRecord:
    """Internal pre-assembly application record (contains audit-only fields stripped before export)."""

    temp_key: str
    ts: str
    name: str
    dob: str
    pin_code: str
    device_id: str
    sim_hash: str
    payout_account_hash: str
    ifsc: str
    amount: int
    channel: str
    # Audit/latent metadata (never written to applications.csv)
    is_fraud: int
    ring_id: Optional[str]
    attack_family: Optional[str]
    subtype: Optional[str]
    legit_pattern: str
    age: int
    city: str
    state: str
    city_tier: int
    employment_type: str
    monthly_income: int
    upi_id: str


class LegitimateGenerator:
    """Generates solo legitimate applications plus realistic benign entity-sharing groups."""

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
        # Track benign shared hub devices (kiosks/CSCs/family) eligible for relation camouflage
        self.kiosk_device_ids: List[str] = []
        self.household_payout_ids: List[str] = []
        self.shared_sim_ids: List[str] = []

    def _next_key(self) -> str:
        k = f"L_{self._seq:05d}"
        self._seq += 1
        return k

    def _make_record(
        self,
        prof: LatentApplicant,
        ts_iso: str,
        device_id: str,
        sim_hash: str,
        payout_id: str,
        pattern: str,
    ) -> InternalApplicationRecord:
        tk = self._next_key()
        self._em.register_usage(tk, "device", device_id)
        self._em.register_usage(tk, "sim", sim_hash)
        self._em.register_usage(tk, "payout", payout_id)
        return InternalApplicationRecord(
            temp_key=tk,
            ts=ts_iso,
            name=prof.name,
            dob=prof.dob,
            pin_code=prof.pin_code,
            device_id=device_id,
            sim_hash=sim_hash,
            payout_account_hash=payout_id,
            ifsc=prof.ifsc,
            amount=prof.amount,
            channel=prof.channel,
            is_fraud=0,
            ring_id=None,
            attack_family=None,
            subtype=None,
            legit_pattern=pattern,
            age=prof.age,
            city=prof.city,
            state=prof.state,
            city_tier=prof.city_tier,
            employment_type=prof.employment_type,
            monthly_income=prof.monthly_income,
            upi_id=prof.upi_id,
        )

    def _add_groups(self, records, count: int, rate: float, build) -> int:
        target, added = int(round(count * rate)), 0
        while added < target:
            group = build()
            records.extend(group)
            added += len(group)
        return added

    def _own_payout(self, prof: LatentApplicant, origin: str) -> str:
        return self._em.create_entity("payout", origin=origin, linked_ifsc=prof.ifsc)

    def _morning(self, hour_lo: int, hour_hi: int):
        base = self._temp.sample_legit_ts()
        return base.replace(hour=int(self._rng.integers(hour_lo, hour_hi)))

    def _kiosk_session(self) -> List[InternalApplicationRecord]:
        """An assisted-service agent files several villagers' loans in one sitting."""
        city = self._app.sample_city()
        pin = self._app.sample_pin_for_city(city)
        dev = self._em.create_entity("device", origin="legit_kiosk", linked_pin=pin)
        ts, out = self._morning(9, 15), []
        for _ in range(int(self._rng.integers(3, 7))):
            prof = self._app.generate(preferred_city=city, channel_override="web", assisted=True)
            prof.pin_code = pin
            out.append(self._make_record(prof, self._temp.format_ts(ts), dev,
                                         self._em.create_entity("sim", origin="legit_kiosk"),
                                         self._own_payout(prof, "legit_kiosk"), "kiosk_session"))
            ts += dt.timedelta(minutes=int(self._rng.integers(8, 40)), seconds=int(self._rng.integers(0, 60)))
        return out

    def _family_evening(self) -> List[InternalApplicationRecord]:
        """Relatives take turns on one phone the same evening, each with their own SIM and account."""
        city = self._app.sample_city()
        pin = self._app.sample_pin_for_city(city)
        dev = self._em.create_entity("device", origin="legit_family", linked_pin=pin)
        head = self._app.generate(preferred_city=city, channel_override="android", allow_common_pool=False)
        surname, first_names, out = head.name.split()[-1], set(), []
        ages = [head.age] + [int(np.clip(head.age + off, 19, 64)) for off in (-3, 23, -22, 4)]
        ts = self._morning(18, 21)
        for age in ages[: int(self._rng.integers(3, 6))]:
            prof = head if not out else self._app.generate(
                preferred_city=city, surname=surname, age_override=age,
                channel_override="android", allow_common_pool=False)
            while prof.name.split()[0] in first_names:
                prof = self._app.generate(preferred_city=city, surname=surname, age_override=age,
                                          channel_override="android", allow_common_pool=False)
            first_names.add(prof.name.split()[0])
            prof.pin_code = pin
            out.append(self._make_record(prof, self._temp.format_ts(ts), dev,
                                         self._em.create_entity("sim", origin="legit_family"),
                                         self._own_payout(prof, "legit_family"), "family_same_evening"))
            ts += dt.timedelta(minutes=int(self._rng.integers(6, 45)), seconds=int(self._rng.integers(0, 60)))
        return out

    def _reissued_sim(self) -> List[InternalApplicationRecord]:
        """A mobile number passes between three unrelated people over the window."""
        sim = self._em.create_entity("sim", origin="legit")
        out, day = [], int(self._rng.integers(0, 15))
        for _ in range(3):
            prof = self._app.generate()
            ts = self._temp.start_dt + dt.timedelta(
                days=day, hours=int(self._rng.integers(7, 23)), minutes=int(self._rng.integers(0, 60)),
                seconds=int(self._rng.integers(0, 60)))
            out.append(self._make_record(prof, self._temp.format_ts(ts),
                                         self._em.create_entity("device", origin="legit"), sim,
                                         self._own_payout(prof, "legit"), "reissued_sim"))
            day += int(self._rng.integers(25, 36))
        return out

    def generate(self, count: int) -> List[InternalApplicationRecord]:
        records: List[InternalApplicationRecord] = []
        remaining = count

        # 1. Family shared-device groups (2-3 family members, same city/PIN & surname, staggered days)
        target_family = int(round(count * self._cfg.legit_family_device_rate))
        used = 0
        while used < target_family and remaining >= 2:
            gsize = min(remaining, int(self._rng.choice([2, 2, 2, 3])))
            city = self._app.sample_city()
            shared_pin = self._app.sample_pin_for_city(city)
            head = self._app.generate(preferred_city=city, allow_common_pool=False)
            surname = head.name.split()[-1]
            shared_dev = self._em.create_entity("device", origin="legit_family", linked_pin=shared_pin)
            anchor_ts = self._temp.sample_legit_ts()

            for i in range(gsize):
                if i == 0:
                    prof = head
                    prof.pin_code = shared_pin
                    ts_dt = anchor_ts
                else:
                    # Realistic family age spread (spouse or adult child/parent)
                    age_off = int(self._rng.choice([-25, -22, -4, -2, 2, 4, 23]))
                    fam_age = int(np.clip(head.age + age_off, 19, 64))
                    prof = self._app.generate(
                        preferred_city=city,
                        surname=surname,
                        age_override=fam_age,
                        channel_override=head.channel if head.channel != "web" else None,
                        allow_common_pool=False,
                    )
                    prof.pin_code = shared_pin
                    ts_dt = self._temp.sample_staggered_after(anchor_ts, min_hours=4.0, max_hours=45 * 24.0)
                # Mostly own SIM & own payout; occasional joint payout (20%)
                sim_id = self._em.create_entity("sim", origin="legit_family")
                if i > 0 and self._rng.random() < 0.20:
                    pay_id = records[-1].payout_account_hash
                    prof.ifsc = records[-1].ifsc
                else:
                    pay_id = self._em.create_entity("payout", origin="legit_family", linked_ifsc=prof.ifsc)
                records.append(self._make_record(prof, self._temp.format_ts(ts_dt), shared_dev, sim_id, pay_id, "family_shared_device"))
            used += gsize
            remaining -= gsize

        # 2. Household shared payout account (spouse/parent joint account, separate or same devices)
        target_hh = int(round(count * self._cfg.legit_household_payout_rate))
        used = 0
        while used < target_hh and remaining >= 2:
            gsize = min(remaining, int(self._rng.choice([2, 2, 2, 2, 3])))
            city = self._app.sample_city()
            shared_pin = self._app.sample_pin_for_city(city)
            head = self._app.generate(preferred_city=city, allow_common_pool=False)
            surname = head.name.split()[-1]
            shared_pay = self._em.create_entity("payout", origin="legit_household", linked_ifsc=head.ifsc, linked_pin=shared_pin)
            self.household_payout_ids.append(shared_pay)
            anchor_ts = self._temp.sample_legit_ts()

            for i in range(gsize):
                if i == 0:
                    prof = head
                    prof.pin_code = shared_pin
                    ts_dt = anchor_ts
                else:
                    fam_age = int(np.clip(head.age + int(self._rng.choice([-24, -3, -1, 1, 3, 25])), 19, 64))
                    prof = self._app.generate(
                        preferred_city=city,
                        surname=surname,
                        age_override=fam_age,
                        ifsc_override=head.ifsc,
                        allow_common_pool=False,
                    )
                    prof.pin_code = shared_pin
                    ts_dt = self._temp.sample_staggered_after(anchor_ts, min_hours=12.0, max_hours=60 * 24.0)
                dev_id = self._em.create_entity("device", origin="legit_household")
                sim_id = self._em.create_entity("sim", origin="legit_household")
                records.append(self._make_record(prof, self._temp.format_ts(ts_dt), dev_id, sim_id, shared_pay, "household_shared_payout"))
            used += gsize
            remaining -= gsize

        # 3. Shared kiosk / cybercafe / assisted-lending devices (legitimate high-degree benign hubs!)
        target_kiosk = int(round(count * self._cfg.legit_kiosk_device_rate))
        used = 0
        while used < target_kiosk and remaining >= 3:
            gsize = min(remaining, int(self._rng.choice([6, 7, 8, 9])))
            city = self._app.sample_city()
            shared_pin = self._app.sample_pin_for_city(city)
            kiosk_ch = "web"
            kiosk_dev = self._em.create_entity("device", origin="legit_kiosk", linked_pin=shared_pin)
            self.kiosk_device_ids.append(kiosk_dev)

            for _ in range(gsize):
                prof = self._app.generate(
                    preferred_city=city,
                    channel_override=kiosk_ch,
                    assisted=True,
                )
                prof.pin_code = shared_pin
                ts_dt = self._temp.sample_legit_ts()
                sim_id = self._em.create_entity("sim", origin="legit_kiosk")
                pay_id = self._em.create_entity("payout", origin="legit_kiosk", linked_ifsc=prof.ifsc)
                records.append(self._make_record(prof, self._temp.format_ts(ts_dt), kiosk_dev, sim_id, pay_id, "kiosk_shared_device"))
            used += gsize
            remaining -= gsize

        # 4. Legitimate SIM reuse (family member hotspot/dual-SIM hand-off or borrower device upgrade)
        target_sim = int(round(count * self._cfg.legit_sim_reuse_rate))
        used = 0
        while used < target_sim and remaining >= 2:
            gsize = min(remaining, 2)
            city = self._app.sample_city()
            shared_pin = self._app.sample_pin_for_city(city)
            head = self._app.generate(preferred_city=city)
            shared_sim = self._em.create_entity("sim", origin="legit_family", linked_pin=shared_pin)
            self.shared_sim_ids.append(shared_sim)
            anchor_ts = self._temp.sample_legit_ts()
            same_person_upgrade = bool(self._rng.random() < 0.45)

            for i in range(gsize):
                if i == 0:
                    prof = head
                    prof.pin_code = shared_pin
                    ts_dt = anchor_ts
                    dev_id = self._em.create_entity("device", origin="legit")
                    pay_id = self._em.create_entity("payout", origin="legit", linked_ifsc=prof.ifsc)
                else:
                    if same_person_upgrade:
                        # Same borrower re-applied on a new phone (different device_id, same SIM/payout/name/dob)
                        prof = LatentApplicant(**head.__dict__)
                        prof.amount = self._app.sample_loan_amount(prof.monthly_income)
                        dev_id = self._em.create_entity("device", origin="legit")
                        pay_id = records[-1].payout_account_hash
                    else:
                        prof = self._app.generate(preferred_city=city, surname=head.name.split()[-1])
                        prof.pin_code = shared_pin
                        dev_id = self._em.create_entity("device", origin="legit")
                        pay_id = self._em.create_entity("payout", origin="legit", linked_ifsc=prof.ifsc)
                    ts_dt = self._temp.sample_staggered_after(anchor_ts, min_hours=24.0, max_hours=55 * 24.0)
                records.append(
                    self._make_record(
                        prof,
                        self._temp.format_ts(ts_dt),
                        dev_id,
                        shared_sim,
                        pay_id,
                        "legit_sim_upgrade" if same_person_upgrade else "legit_shared_sim",
                    )
                )
            used += gsize
            remaining -= gsize

        # 5. Repeat honest borrower (same person, same device + SIM + payout, two separate small requests)
        target_repeat = int(round(count * self._cfg.legit_multi_app_same_person_rate))
        used = 0
        while used < target_repeat and remaining >= 2:
            prof1 = self._app.generate()
            dev_id = self._em.create_entity("device", origin="legit_repeat")
            sim_id = self._em.create_entity("sim", origin="legit_repeat")
            pay_id = self._em.create_entity("payout", origin="legit_repeat", linked_ifsc=prof1.ifsc)
            ts1 = self._temp.sample_legit_ts()
            ts2 = self._temp.sample_staggered_after(ts1, min_hours=7 * 24.0, max_hours=65 * 24.0)

            prof2 = LatentApplicant(**prof1.__dict__)
            prof2.amount = self._app.sample_loan_amount(prof1.monthly_income)
            if self._rng.random() < 0.25:
                prof2.name, _ = self._app.mutate_identity(prof1.name, prof1.dob)
            records.append(self._make_record(prof1, self._temp.format_ts(ts1), dev_id, sim_id, pay_id, "repeat_honest_borrower"))
            records.append(self._make_record(prof2, self._temp.format_ts(ts2), dev_id, sim_id, pay_id, "repeat_honest_borrower"))
            used += 2
            remaining -= 2

        # 6. Honest look-alikes of fraud. Each block draws no random numbers when its rate is 0.
        remaining -= self._add_groups(records, count, self._cfg.legit_kiosk_session_rate, self._kiosk_session)
        remaining -= self._add_groups(records, count, self._cfg.legit_family_evening_rate, self._family_evening)
        remaining -= self._add_groups(records, count, self._cfg.legit_reissued_sim_rate, self._reissued_sim)

        # 7. Independent solo legitimate applications
        for _ in range(remaining):
            prof = self._app.generate()
            dev_id = self._em.create_entity("device", origin="legit")
            sim_id = self._em.create_entity("sim", origin="legit")
            pay_id = self._em.create_entity("payout", origin="legit", linked_ifsc=prof.ifsc)
            ts_dt = self._temp.sample_legit_ts()
            records.append(self._make_record(prof, self._temp.format_ts(ts_dt), dev_id, sim_id, pay_id, "solo_legit"))

        return records
