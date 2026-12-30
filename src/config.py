"""Central configuration manager for the PS-02 synthetic loan application generator."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

OFFICIAL_APPS_COLUMNS = [
    "application_id", "ts", "name", "dob", "pin_code", "device_id",
    "sim_hash", "payout_account_hash", "ifsc", "amount", "channel",
]
OFFICIAL_LABELS_COLUMNS = ["application_id", "ring_id"]
OFFICIAL_CHANNELS = ["android", "ios", "web"]

ATTACK_FAMILIES = [
    "shared_payout_account",
    "device_sim_farm",
    "temporal_coordinated_burst",
    "multi_relational_aml_inspired",
    "identity_camouflage",
]


@dataclass
class RingSpec:
    """Specification for a single coordinated fraud ring."""
    ring_id: str
    attack_family: str
    subtype: str
    size: int
    temporal_profile: str  # short_burst | spike_drop | moderate_cluster | distributed | multi_peak
    shared_payout_count: int = 1
    shared_device_count: int = 1
    shared_sim_count: int = 1
    partial_drop_rate: float = 0.0
    camouflage_override: Optional[float] = None
    relation_camo_rate: Optional[float] = None
    identity_mutation_rate: float = 0.0
    city_concentration: float = 0.35
    hidden_lockstep_count: int = 0
    description: str = ""


@dataclass
class GeneratorConfig:
    """Top-level reproducible configuration for dataset generation."""
    seed: int = 42
    total_applications: int = 5000
    start_date: str = "2026-09-01T00:00:00"
    window_days: int = 89

    min_fraud_rate: float = 0.02
    max_fraud_rate: float = 0.10
    target_fraud_rate: float = 0.052

    min_amount: int = 1000
    max_amount: int = 50000
    amount_grid_step: int = 500

    # Legitimate entity sharing rates (honest payout & SIM rarely shared, degree <= 3)
    legit_family_device_rate: float = 0.050
    legit_household_payout_rate: float = 0.015
    legit_kiosk_device_rate: float = 0.032
    legit_sim_reuse_rate: float = 0.018
    legit_multi_app_same_person_rate: float = 0.018

    # Honest look-alikes of fraud (share of honest rows). 0 = off, which reproduces the earlier datasets exactly.
    legit_kiosk_session_rate: float = 0.0    # agent files 3-6 villagers' loans on one web terminal in a morning
    legit_family_evening_rate: float = 0.0   # 3-5 relatives apply from one phone on the same evening
    legit_reissued_sim_rate: float = 0.0     # one mobile number held by three strangers, weeks apart

    feature_camouflage_strength: float = 0.78
    relation_camouflage_rate: float = 0.12
    temporal_burst_intensity: float = 1.0
    background_salary_spike_strength: float = 0.28
    legit_name_collision_boost: float = 0.08

    attack_family_proportions: Dict[str, float] = field(
        default_factory=lambda: {
            "shared_payout_account": 0.24,
            "device_sim_farm": 0.22,
            "temporal_coordinated_burst": 0.18,
            "multi_relational_aml_inspired": 0.24,
            "identity_camouflage": 0.12,
        }
    )

    rings: List[RingSpec] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.rings:
            self.rings = default_rings_for_count(
                total_apps=self.total_applications,
                target_fraud_rate=self.target_fraud_rate,
                proportions=self.attack_family_proportions,
            )

    def validate(self) -> None:
        if self.total_applications < 100:
            raise ValueError("total_applications must be >= 100")
        if not (1 <= self.window_days <= 90):
            raise ValueError("window_days must be in [1, 90]")
        total_fraud = sum(r.size for r in self.rings)
        rate = total_fraud / self.total_applications
        if not (self.min_fraud_rate <= rate <= self.max_fraud_rate):
            raise ValueError(f"Fraud rate {rate:.4f} outside [{self.min_fraud_rate}, {self.max_fraud_rate}]")
        if len({r.ring_id for r in self.rings}) < 3:
            raise ValueError("At least 3 distinct fraud rings required")
        if len({r.attack_family for r in self.rings}) < 2:
            raise ValueError("At least 2 distinct attack families required")

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, path: str | Path) -> "GeneratorConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        rings = [RingSpec(**r) for r in raw.pop("rings", [])]
        return cls(**raw, rings=rings)


def submission_config(seed: int = 42) -> GeneratorConfig:
    """Configuration of the submitted testcases/: the 11 default rings plus two harder ones and honest look-alikes."""
    rings = default_rings_for_count() + [
        RingSpec(
            ring_id="R12",
            attack_family="device_sim_farm",
            subtype="rotating_phone_pool",
            size=15,
            temporal_profile="moderate_cluster",
            shared_payout_count=15,
            shared_device_count=5,
            shared_sim_count=15,
            camouflage_override=0.0,
            relation_camo_rate=0.0,
            identity_mutation_rate=0.35,
            city_concentration=1.0,
            description="15 apps across 5 phones used by 3 people each, fresh SIM and account every time, one PIN.",
        ),
        RingSpec(
            ring_id="R13",
            attack_family="identity_camouflage",
            subtype="pin_hopping_identity",
            size=12,
            temporal_profile="moderate_cluster",
            shared_payout_count=12,
            shared_device_count=12,
            shared_sim_count=12,
            relation_camo_rate=0.0,
            identity_mutation_rate=1.0,
            city_concentration=0.0,
            hidden_lockstep_count=12,
            description="One person applying 12 times with spelling changes, a new PIN and all-new identifiers each time.",
        ),
    ]
    size = sum(r.size for r in rings)
    return GeneratorConfig(
        seed=seed, target_fraud_rate=size / 5000, rings=rings,
        legit_kiosk_session_rate=0.012, legit_family_evening_rate=0.008, legit_reissued_sim_rate=0.005,
    )


def default_rings_for_count(
    total_apps: int = 5000,
    target_fraud_rate: float = 0.052,
    proportions: Optional[Dict[str, float]] = None,
) -> List[RingSpec]:
    """Build 10 structurally diverse fraud rings (260 members = 5.20% of 5,000).

    Follows the low-degree chain principle: honest payout/SIM degree stays <= 3, and
    most fraud rings also keep payout/SIM degree <= 3 by linking via chains/cycles/pods
    so no simple degree cutoff can trivially separate fraud from honest rows.
    """
    template = [
        RingSpec(
            ring_id="R01",
            attack_family="shared_payout_account",
            subtype="compact_mule_funnel",
            size=18,
            temporal_profile="short_burst",
            shared_payout_count=3,
            shared_device_count=18,
            shared_sim_count=18,
            identity_mutation_rate=0.20,
            city_concentration=0.45,
            description="18 applicants funneling into 3 bridged mule accounts (6 per account) in a short burst.",
        ),
        RingSpec(
            ring_id="R02",
            attack_family="shared_payout_account",
            subtype="low_degree_payout_chain",
            size=27,
            temporal_profile="moderate_cluster",
            shared_payout_count=9,
            shared_device_count=27,
            shared_sim_count=27,
            identity_mutation_rate=0.75,
            city_concentration=0.80,
            description="27 apps keeping payout degree strictly <= 3 (9 mule accounts x 3 apps), linked via alternating device/fuzzy bridges.",
        ),
        RingSpec(
            ring_id="R03",
            attack_family="shared_payout_account",
            subtype="low_and_slow_tri_account",
            size=24,
            temporal_profile="distributed",
            shared_payout_count=8,
            shared_device_count=24,
            shared_sim_count=24,
            camouflage_override=0.88,
            relation_camo_rate=0.16,
            identity_mutation_rate=0.70,
            city_concentration=0.75,
            description="24 low-and-slow apps over 35 days with payout degree <= 3 bridged across time.",
        ),
        RingSpec(
            ring_id="R04",
            attack_family="device_sim_farm",
            subtype="single_device_fresh_sims",
            size=16,
            temporal_profile="short_burst",
            shared_payout_count=16,
            shared_device_count=2,
            shared_sim_count=16,
            identity_mutation_rate=0.55,
            city_concentration=0.65,
            description="16 apps across 2 farm handsets rotating fresh SIMs and mutated identities.",
        ),
        RingSpec(
            ring_id="R05",
            attack_family="device_sim_farm",
            subtype="low_degree_sim_chain",
            size=27,
            temporal_profile="moderate_cluster",
            shared_payout_count=27,
            shared_device_count=9,
            shared_sim_count=9,
            identity_mutation_rate=0.70,
            city_concentration=0.75,
            description="27 apps keeping both device and SIM degree <= 3 in a staggered device-SIM relay chain.",
        ),
        RingSpec(
            ring_id="R06",
            attack_family="device_sim_farm",
            subtype="small_sim_ring",
            size=9,
            temporal_profile="moderate_cluster",
            shared_payout_count=9,
            shared_device_count=9,
            shared_sim_count=3,
            identity_mutation_rate=0.75,
            city_concentration=0.85,
            description="Small hard-to-catch ring (9 apps) keeping SIM degree <= 3 over 4 days.",
        ),
        RingSpec(
            ring_id="R07",
            attack_family="temporal_coordinated_burst",
            subtype="spike_drop_lockstep",
            size=30,
            temporal_profile="spike_drop",
            shared_payout_count=30,
            shared_device_count=10,
            shared_sim_count=10,
            camouflage_override=0.80,
            relation_camo_rate=0.10,
            identity_mutation_rate=0.75,
            city_concentration=0.85,
            hidden_lockstep_count=6,
            description="30 apps in HoloScope spike-and-drop waves (6 members share zero entities, linked only by lockstep timing/PIN/fuzzy ID).",
        ),
        RingSpec(
            ring_id="R08",
            attack_family="temporal_coordinated_burst",
            subtype="bridged_twin_clusters",
            size=24,
            temporal_profile="multi_peak",
            shared_payout_count=8,
            shared_device_count=8,
            shared_sim_count=24,
            identity_mutation_rate=0.70,
            city_concentration=0.80,
            hidden_lockstep_count=4,
            description="24 apps in multi-peak twin waves with payout/device degree <= 3 and 4 zero-entity lockstep members.",
        ),
        RingSpec(
            ring_id="R09",
            attack_family="multi_relational_aml_inspired",
            subtype="cyclic_entity_chain",
            size=30,
            temporal_profile="distributed",
            shared_payout_count=15,
            shared_device_count=15,
            shared_sim_count=15,
            camouflage_override=0.82,
            relation_camo_rate=0.12,
            identity_mutation_rate=0.20,
            city_concentration=0.35,
            description="AMLSim-inspired closed cyclic chain: 30 apps where every entity has degree strictly 2 (no hub).",
        ),
        RingSpec(
            ring_id="R10",
            attack_family="multi_relational_aml_inspired",
            subtype="scatter_gather_low_deg",
            size=25,
            temporal_profile="moderate_cluster",
            shared_payout_count=9,
            shared_device_count=9,
            shared_sim_count=9,
            identity_mutation_rate=0.25,
            city_concentration=0.40,
            description="AMLSim scatter-gather chain keeping entity degrees <= 3 across device, SIM, and payout layers.",
        ),
        RingSpec(
            ring_id="R11",
            attack_family="identity_camouflage",
            subtype="identity_clone_burst",
            size=30,
            temporal_profile="short_burst",
            shared_payout_count=30,
            shared_device_count=30,
            shared_sim_count=30,
            camouflage_override=0.85,
            relation_camo_rate=0.0,
            identity_mutation_rate=1.0,
            city_concentration=1.0,
            hidden_lockstep_count=30,
            description="Zero exact ID reuse: 30 apps with fresh device/SIM/payout linked by fuzzy name/DOB clones + tight burst + PIN.",
        ),
    ]

    if total_apps == 5000 and abs(target_fraud_rate - 0.052) < 0.005:
        return template

    base_sum = sum(r.size for r in template)
    desired_total = int(round(total_apps * target_fraud_rate))
    desired_total = max(int(total_apps * 0.021) + 1, min(int(total_apps * 0.095), desired_total))
    scale = desired_total / base_sum
    scaled = []
    for r in template:
        new_size = max(3, int(round(r.size * scale)))
        scaled.append(RingSpec(**{**asdict(r), "size": new_size}))
    diff = desired_total - sum(r.size for r in scaled)
    if diff != 0:
        idx = max(range(len(scaled)), key=lambda i: scaled[i].size)
        scaled[idx].size = max(3, scaled[idx].size + diff)
    return scaled
