"""Central configuration manager for the PS-02 synthetic loan application generator."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


OFFICIAL_APPS_COLUMNS = [
    "application_id",
    "ts",
    "name",
    "dob",
    "pin_code",
    "device_id",
    "sim_hash",
    "payout_account_hash",
    "ifsc",
    "amount",
    "channel",
]

OFFICIAL_LABELS_COLUMNS = ["application_id", "ring_id"]
OFFICIAL_CHANNELS = ["android", "ios", "web"]

ATTACK_FAMILIES = [
    "shared_payout_account",
    "device_sim_farm",
    "temporal_coordinated_burst",
    "multi_relational_aml_inspired",
]


@dataclass
class RingSpec:
    """Specification for a single coordinated fraud ring."""

    ring_id: str
    attack_family: str
    subtype: str
    size: int
    temporal_profile: str  # short_burst | moderate_cluster | distributed | multi_peak
    shared_payout_count: int = 1
    shared_device_count: int = 1
    shared_sim_count: int = 1
    partial_drop_rate: float = 0.0
    camouflage_override: Optional[float] = None
    relation_camo_rate: Optional[float] = None
    identity_mutation_rate: float = 0.0
    city_concentration: float = 0.35
    description: str = ""


@dataclass
class GeneratorConfig:
    """Top-level reproducible configuration for dataset generation."""

    seed: int = 42
    total_applications: int = 5000
    start_date: str = "2026-09-01T00:00:00"
    window_days: int = 89  # Strict margin under checker's (max-min).days <= 90

    # Bounds aligned with PS-02 bfb_checker.py
    min_fraud_rate: float = 0.02
    max_fraud_rate: float = 0.10
    target_fraud_rate: float = 0.056  # Used when auto-scaling rings

    # Amount bounds (INR, per PS-02 schema)
    min_amount: int = 1000
    max_amount: int = 50000
    amount_grid_step: int = 500

    # Legitimate entity sharing rates (fraction of legitimate apps placed in sharing groups)
    legit_family_device_rate: float = 0.055     # Family members sharing 1 smartphone
    legit_household_payout_rate: float = 0.032  # Joint/spouse/household shared payout acct
    legit_kiosk_device_rate: float = 0.028      # Shared CSC/assisted/cybercafe devices
    legit_sim_reuse_rate: float = 0.030         # Same SIM reapplying/shared family SIM
    legit_multi_app_same_person_rate: float = 0.015  # Repeat honest borrower within 90d

    # Global camouflage & noise controls
    feature_camouflage_strength: float = 0.72   # 0 = distinct fraud features, 1 = match legit dist
    relation_camouflage_rate: float = 0.18      # Prob. a ring member touches a benign shared hub/kiosk
    temporal_burst_intensity: float = 1.0       # Scales tightness of burst/cluster windows (>1 looser)
    background_salary_spike_strength: float = 0.28  # Legitimate early-month activity bump
    legit_name_collision_boost: float = 0.12    # Chance legit uses common Indian name pool

    # Attack-family proportions (used only if build_rings_from_proportions is invoked)
    attack_family_proportions: Dict[str, float] = field(
        default_factory=lambda: {
            "shared_payout_account": 0.30,
            "device_sim_farm": 0.27,
            "temporal_coordinated_burst": 0.17,
            "multi_relational_aml_inspired": 0.26,
        }
    )

    # Ring definitions (sum of sizes = 292 out of 5000 = 5.84%)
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
        if not (0.0 <= self.feature_camouflage_strength <= 1.0):
            raise ValueError("feature_camouflage_strength must be in [0, 1]")
        if not (0.0 <= self.relation_camouflage_rate <= 1.0):
            raise ValueError("relation_camouflage_rate must be in [0, 1]")
        total_fraud = sum(r.size for r in self.rings)
        rate = total_fraud / self.total_applications
        if not (self.min_fraud_rate <= rate <= self.max_fraud_rate):
            raise ValueError(
                f"Fraud rate {rate:.4f} ({total_fraud}/{self.total_applications}) "
                f"outside [{self.min_fraud_rate}, {self.max_fraud_rate}]"
            )
        if len({r.ring_id for r in self.rings}) < 3:
            raise ValueError("At least 3 distinct fraud rings required")
        if len({r.attack_family for r in self.rings}) < 2:
            raise ValueError("At least 2 distinct attack families required")
        for r in self.rings:
            if r.size < 2:
                raise ValueError(f"Ring {r.ring_id} must have size >= 2")
            if r.attack_family not in ATTACK_FAMILIES:
                raise ValueError(f"Unknown attack_family: {r.attack_family}")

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


def default_rings_for_count(
    total_apps: int = 5000,
    target_fraud_rate: float = 0.0584,
    proportions: Optional[Dict[str, float]] = None,
) -> List[RingSpec]:
    """Build 11 structurally diverse fraud rings scaled cleanly to total_apps."""
    # Canonical template sizes summing to 292 (5.84% of 5000)
    template = [
        RingSpec(
            ring_id="R01",
            attack_family="shared_payout_account",
            subtype="single_mule_short_burst",
            size=22,
            temporal_profile="short_burst",
            shared_payout_count=1,
            shared_device_count=22,
            shared_sim_count=22,
            partial_drop_rate=0.09,
            identity_mutation_rate=0.10,
            city_concentration=0.30,
            description="22 distinct-looking applicants funneling into 1 mule payout account in a short burst, with device-level kiosk relation camouflage.",
        ),
        RingSpec(
            ring_id="R02",
            attack_family="shared_payout_account",
            subtype="dual_mule_moderate_cluster",
            size=34,
            temporal_profile="moderate_cluster",
            shared_payout_count=2,
            shared_device_count=16,
            shared_sim_count=20,
            partial_drop_rate=0.15,
            identity_mutation_rate=0.15,
            city_concentration=0.45,
            description="34 applications splitting payouts across 2 mule accounts over 2-4 days with partial device/SIM reuse.",
        ),
        RingSpec(
            ring_id="R03",
            attack_family="shared_payout_account",
            subtype="low_and_slow_tri_account",
            size=30,
            temporal_profile="distributed",
            shared_payout_count=3,
            shared_device_count=24,
            shared_sim_count=26,
            partial_drop_rate=0.18,
            camouflage_override=0.88,
            relation_camo_rate=0.25,
            identity_mutation_rate=0.0,
            city_concentration=0.20,
            description="30 low-and-slow applications distributed across ~35 days using 3 rotated payout accounts and high feature camouflage.",
        ),
        RingSpec(
            ring_id="R04",
            attack_family="device_sim_farm",
            subtype="single_device_fresh_sims",
            size=19,
            temporal_profile="short_burst",
            shared_payout_count=19,
            shared_device_count=1,
            shared_sim_count=19,
            partial_drop_rate=0.05,
            identity_mutation_rate=0.45,
            city_concentration=0.65,
            description="19 applications from 1 primary handset using fresh SIMs and a mix of mutated and distinct synthetic identities.",
        ),
        RingSpec(
            ring_id="R05",
            attack_family="device_sim_farm",
            subtype="sim_pool_rotating_devices",
            size=27,
            temporal_profile="moderate_cluster",
            shared_payout_count=22,
            shared_device_count=12,
            shared_sim_count=3,
            partial_drop_rate=0.14,
            identity_mutation_rate=0.20,
            city_concentration=0.50,
            description="27 applications rotating 3 SIM identifiers across 12 handsets with mostly separate payout accounts.",
        ),
        RingSpec(
            ring_id="R06",
            attack_family="device_sim_farm",
            subtype="overlapping_device_sim_matrix",
            size=33,
            temporal_profile="multi_peak",
            shared_payout_count=11,
            shared_device_count=4,
            shared_sim_count=5,
            partial_drop_rate=0.22,
            identity_mutation_rate=0.25,
            city_concentration=0.40,
            description="33 applications overlapping across 4 devices and 5 SIMs in multi-peak waves, with partial payout sharing.",
        ),
        RingSpec(
            ring_id="R07",
            attack_family="temporal_coordinated_burst",
            subtype="multi_peak_sparse_links",
            size=29,
            temporal_profile="multi_peak",
            shared_payout_count=8,
            shared_device_count=9,
            shared_sim_count=10,
            partial_drop_rate=0.25,
            camouflage_override=0.82,
            relation_camo_rate=0.28,
            identity_mutation_rate=0.10,
            city_concentration=0.30,
            description="29 applications firing in 3 tight synchronized waves over 40 days with sparse cross-wave entity sharing.",
        ),
        RingSpec(
            ring_id="R08",
            attack_family="temporal_coordinated_burst",
            subtype="bridged_twin_clusters",
            size=21,
            temporal_profile="short_burst",
            shared_payout_count=3,
            shared_device_count=3,
            shared_sim_count=14,
            partial_drop_rate=0.15,
            identity_mutation_rate=0.15,
            city_concentration=0.55,
            description="21 applications in two tightly timed sub-clusters bridged by a shared payout/device entity within a single burst window.",
        ),
        RingSpec(
            ring_id="R09",
            attack_family="multi_relational_aml_inspired",
            subtype="scatter_gather_projection",
            size=28,
            temporal_profile="moderate_cluster",
            shared_payout_count=2,
            shared_device_count=3,
            shared_sim_count=7,
            partial_drop_rate=0.12,
            identity_mutation_rate=0.10,
            city_concentration=0.35,
            description="AMLSim scatter-gather adapted to app-entity tuples: 3 seed devices fanning across 7 intermediate SIMs and gathering into 2 payout accounts.",
        ),
        RingSpec(
            ring_id="R10",
            attack_family="multi_relational_aml_inspired",
            subtype="cyclic_entity_chain",
            size=22,
            temporal_profile="distributed",
            shared_payout_count=7,
            shared_device_count=8,
            shared_sim_count=7,
            partial_drop_rate=0.0,
            camouflage_override=0.80,
            relation_camo_rate=0.18,
            identity_mutation_rate=0.0,
            city_concentration=0.25,
            description="AMLSim cycle adapted to app-entity bipartite graph: 22 apps form a closed loop sharing alternating device, SIM, and payout nodes (low max degree).",
        ),
        RingSpec(
            ring_id="R11",
            attack_family="multi_relational_aml_inspired",
            subtype="gather_scatter_bipartite",
            size=27,
            temporal_profile="multi_peak",
            shared_payout_count=6,
            shared_device_count=5,
            shared_sim_count=4,
            partial_drop_rate=0.16,
            identity_mutation_rate=0.15,
            city_concentration=0.35,
            description="AMLSim gather-scatter / stacked bipartite adapted to app-entity edges: multiple seed SIMs converge on shared payouts and scatter across devices.",
        ),
    ]

    if total_apps == 5000 and abs(target_fraud_rate - 0.0584) < 0.005:
        return template

    # Scale proportionally while preserving minimum size >= 3 and bounds
    base_sum = sum(r.size for r in template)
    desired_total = int(round(total_apps * target_fraud_rate))
    desired_total = max(int(total_apps * 0.021) + 1, min(int(total_apps * 0.095), desired_total))
    scale = desired_total / base_sum
    scaled = []
    for r in template:
        new_size = max(3, int(round(r.size * scale)))
        rc = RingSpec(**{**asdict(r), "size": new_size})
        scaled.append(rc)
    # Trim/pad largest ring to match desired_total
    diff = desired_total - sum(r.size for r in scaled)
    if diff != 0:
        idx = max(range(len(scaled)), key=lambda i: scaled[i].size)
        scaled[idx].size = max(3, scaled[idx].size + diff)
    return scaled
