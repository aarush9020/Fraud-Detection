"""PS-02 graph + temporal fraud detector.

Inference uses only the public applications.csv fields. It never loads labels.csv,
ring metadata, or generator internals. Scores are bounded risk indices, not
calibrated probabilities.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from typing import Any, Iterable

import networkx as nx

from .graph_builder import ENTITY_FIELDS, build_graph


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds and reproducibility settings for PS-02 inference."""

    min_ring_size: int = 3
    louvain_min_component_size: int = 8
    louvain_resolution: float = 1.0
    louvain_seed: int = 42
    ring_threshold: float = 0.65
    structural_core_min_component_size: int = 12

    def validate(self) -> None:
        if self.min_ring_size < 2:
            raise ValueError("min_ring_size must be at least 2")
        if self.louvain_min_component_size < 2:
            raise ValueError("louvain_min_component_size must be at least 2")
        if self.louvain_resolution <= 0:
            raise ValueError("louvain_resolution must be positive")
        if not 0.0 <= self.ring_threshold <= 1.0:
            raise ValueError("ring_threshold must be between 0 and 1")
        if self.structural_core_min_component_size < 3:
            raise ValueError("structural_core_min_component_size must be at least 3")


# Saturating transforms keep very large hubs from dominating the score.
def _sat(value: float, scale: float) -> float:
    value = max(0.0, float(value))
    return 1.0 - math.exp(-value / scale)


def _normalise_rows(rows: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Copy rows and make missing entity IDs unique instead of linking all blanks."""
    normalised: list[dict[str, Any]] = []
    missing = {field: 0 for field in ENTITY_FIELDS}
    for index, source in enumerate(rows):
        if not isinstance(source, dict):
            try:
                row = dict(source)
            except Exception as exc:  # pragma: no cover - defensive input validation
                raise TypeError(f"row {index} must be a mapping") from exc
        else:
            row = dict(source)

        for field in (*ENTITY_FIELDS, "ts"):
            if field not in row:
                raise ValueError(f"row {index} is missing required field: {field}")

        for field in ENTITY_FIELDS:
            value = row.get(field)
            if value is None or not str(value).strip():
                missing[field] += 1
                # Unique sentinel prevents missing values from creating false edges.
                row[field] = f"__MISSING__{field}__ROW__{index}"
            else:
                row[field] = str(value).strip()
        normalised.append(row)
    return normalised, missing


def _parse_times(rows: list[dict[str, Any]]) -> tuple[list[datetime | None], int]:
    parsed: list[datetime | None] = []
    invalid = 0
    for row in rows:
        try:
            value = datetime.fromisoformat(str(row["ts"]))
            if value.tzinfo is not None:
                value = value.astimezone(timezone.utc).replace(tzinfo=None)
            parsed.append(value)
        except (TypeError, ValueError, OverflowError):
            parsed.append(None)
            invalid += 1
    return parsed, invalid


def _entity_degrees_and_bursts(
    rows: list[dict[str, Any]],
    times: list[datetime | None],
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Per-entity-type peer counts and prior-72-hour shared-entity activity."""
    degrees = {field: [0] * len(rows) for field in ENTITY_FIELDS}
    bursts = {field: [0] * len(rows) for field in ENTITY_FIELDS}
    groups: dict[str, dict[str, list[int]]] = {
        field: defaultdict(list) for field in ENTITY_FIELDS
    }
    for index, row in enumerate(rows):
        for field in ENTITY_FIELDS:
            groups[field][row[field]].append(index)

    window = timedelta(hours=72)
    for field in ENTITY_FIELDS:
        for members in groups[field].values():
            for index in members:
                degrees[field][index] = len(members) - 1
            timed_members = sorted(
                ((times[index], index) for index in members if times[index] is not None),
                key=lambda pair: (pair[0], pair[1]),
            )
            left = 0
            for right, (timestamp, index) in enumerate(timed_members):
                while left <= right and timestamp - timed_members[left][0] > window:
                    left += 1
                bursts[field][index] = right - left
    return degrees, bursts


def _communities(
    graph: nx.Graph,
    config: DetectorConfig,
) -> tuple[list[list[int]], dict[int, int], dict[int, float]]:
    """Partition connected components deterministically and collect structure."""
    all_groups: list[list[int]] = []
    component_sizes: dict[int, int] = {}
    community_density: dict[int, float] = {}

    components = sorted(
        (sorted(component) for component in nx.connected_components(graph)),
        key=lambda members: members[0] if members else -1,
    )
    for component in components:
        subgraph = graph.subgraph(component)
        component_size = len(component)
        if component_size >= config.louvain_min_component_size:
            try:
                partitions = nx.community.louvain_communities(
                    subgraph,
                    weight="weight",
                    resolution=config.louvain_resolution,
                    seed=config.louvain_seed,
                )
            except (AttributeError, nx.NetworkXError, ZeroDivisionError):
                try:
                    partitions = nx.community.greedy_modularity_communities(
                        subgraph, weight="weight"
                    )
                except (nx.NetworkXError, ZeroDivisionError):
                    partitions = [set(component)]
        else:
            partitions = [set(component)]

        for partition in partitions:
            members = sorted(int(node) for node in partition)
            if not members:
                continue
            density = float(nx.density(subgraph.subgraph(members)))
            all_groups.append(members)
            for node in members:
                component_sizes[node] = component_size
                community_density[node] = density

    all_groups.sort(key=lambda members: members[0])
    return all_groups, component_sizes, community_density


def _temporal_neighbour_counts(
    graph: nx.Graph,
    times: list[datetime | None],
) -> tuple[list[int], list[int]]:
    within_24h = [0] * len(times)
    within_72h = [0] * len(times)
    for left, right in graph.edges():
        t_left, t_right = times[left], times[right]
        if t_left is None or t_right is None:
            continue
        delta_hours = abs((t_left - t_right).total_seconds()) / 3600.0
        if delta_hours <= 24.0:
            within_24h[left] += 1
            within_24h[right] += 1
        if delta_hours <= 72.0:
            within_72h[left] += 1
            within_72h[right] += 1
    return within_24h, within_72h


def _structural_core_groups(
    graph: nx.Graph,
    component_sizes: dict[int, int],
    entity_type_diversity: list[int],
    config: DetectorConfig,
) -> list[list[int]]:
    """Find low-degree, multi-entity 2-core groups missed by dense communities.

    This catches cyclic/chain-like multi-relational structures without requiring
    high raw degree or high clustering density.
    """
    core = nx.k_core(graph, k=2)
    groups: list[list[int]] = []
    for component in nx.connected_components(graph):
        members = list(component)
        if len(members) < config.structural_core_min_component_size:
            continue
        candidate_nodes = [
            node
            for node in members
            if node in core
            and entity_type_diversity[node] >= 2
        ]
        if len(candidate_nodes) < config.min_ring_size:
            continue
        induced = graph.subgraph(candidate_nodes)
        for subcomponent in nx.connected_components(induced):
            candidate_group = sorted(int(node) for node in subcomponent)
            if len(candidate_group) >= config.min_ring_size:
                groups.append(candidate_group)
    groups.sort(key=lambda members: members[0])
    return groups


def _base_risk_contributions(
    index: int,
    graph_features: dict[str, Any],
    community_size: int,
    component_size: int,
    degrees: dict[str, list[int]],
    bursts: dict[str, list[int]],
    temporal_24h: list[int],
) -> dict[str, float]:
    """Explainable base risk contributions; weights sum to 1.0."""
    return {
        "community_size": 0.35 * _sat(community_size, 5.0),
        "component_size": 0.15 * _sat(component_size, 8.0),
        "max_entity_degree": 0.10 * _sat(
            float(graph_features.get("max_entity_degree", 0.0)), 4.0
        ),
        "weighted_connectivity": 0.10 * _sat(
            float(graph_features.get("weighted_degree", 0.0)), 5.0
        ),
        "multi_relation_support": 0.10 * _sat(
            float(graph_features.get("relation_count", 0.0)), 5.0
        ),
        "temporal_neighbours_24h": 0.10 * _sat(temporal_24h[index], 4.0),
        "shared_payout_degree": 0.05 * _sat(
            degrees["payout_account_hash"][index], 3.0
        ),
        "shared_device_degree": 0.05 * _sat(degrees["device_id"][index], 4.0),
        "shared_sim_degree": 0.05 * _sat(degrees["sim_hash"][index], 3.0),
        "payout_burst_72h": 0.05 * _sat(
            bursts["payout_account_hash"][index], 3.0
        ),
    }


def score_applications_detailed(
    rows: list[dict[str, Any]],
    config: DetectorConfig | None = None,
) -> dict[str, Any]:
    """Score applications and return ring candidates, explanations and diagnostics.

    The risk score is a deterministic [0, 1] index, not a calibrated probability.
    Only the public application rows supplied by the caller are accessed.
    """
    config = config or DetectorConfig()
    config.validate()
    if not rows:
        return {
            "scores": [],
            "ring_ids": [],
            "explanations": [],
            "rings": [],
            "diagnostics": {
                "applications": 0,
                "graph_edges": 0,
                "connected_components": 0,
                "communities": 0,
                "candidate_rings": 0,
                "structural_core_rings": 0,
                "community_rings": 0,
                "invalid_timestamps": 0,
                "missing_entities": {field: 0 for field in ENTITY_FIELDS},
            },
        }

    working_rows, missing_entities = _normalise_rows(rows)
    times, invalid_timestamps = _parse_times(working_rows)
    graph, graph_features = build_graph(working_rows)
    degrees, bursts = _entity_degrees_and_bursts(working_rows, times)
    temporal_24h, temporal_72h = _temporal_neighbour_counts(graph, times)
    groups, component_sizes, community_densities = _communities(graph, config)
    community_size_by_node = {node: len(group) for group in groups for node in group}

    entity_type_diversity = [
        sum(degrees[field][index] > 0 for field in ENTITY_FIELDS)
        for index in range(len(rows))
    ]
    two_core = nx.k_core(graph, k=2)
    two_core_nodes = set(two_core.nodes())
    raw_degree = dict(graph.degree())
    clustering = nx.clustering(graph)

    scores = [0.0] * len(rows)
    ring_ids = [""] * len(rows)
    explanations: list[dict[str, Any]] = [{} for _ in rows]
    risk_contributions: list[dict[str, float]] = [{} for _ in rows]

    for group in groups:
        for index in group:
            contribution = _base_risk_contributions(
                index=index,
                graph_features=graph_features[index],
                community_size=len(group),
                component_size=component_sizes.get(index, 1),
                degrees=degrees,
                bursts=bursts,
                temporal_24h=temporal_24h,
            )
            # A closed, low-degree multi-entity core is a distinct signal from a
            # dense clique. It is deliberately capped and separately explained.
            cycle_pattern = (
                index in two_core_nodes
                and component_sizes.get(index, 1) >= config.structural_core_min_component_size
                and entity_type_diversity[index] >= 2
                and raw_degree.get(index, 0) <= 3
                and clustering.get(index, 0.0) <= 0.15
            )
            cycle_bonus = 0.18 if cycle_pattern else 0.0
            contribution["multi_relational_cycle_bonus"] = cycle_bonus
            score = min(1.0, max(0.0, sum(contribution.values())))
            scores[index] = score
            risk_contributions[index] = contribution

    # Ring candidates are generated from two complementary structures:
    # (1) connected multi-relational 2-core groups for sparse cycles, and
    # (2) high-risk Louvain communities for denser coordinated clusters.
    structural_groups = _structural_core_groups(
        graph, component_sizes, entity_type_diversity, config
    )
    structural_nodes = {node for group in structural_groups for node in group}
    ring_candidates: list[tuple[str, list[int], float]] = []

    for group in structural_groups:
        confidence = sum(scores[index] for index in group) / len(group)
        ring_candidates.append(("multi_relational_core", group, confidence))

    for group in groups:
        if len(group) < config.min_ring_size:
            continue
        # Do not duplicate or contaminate a structural-core ring with a broader
        # community that merely touches it through a shared kiosk/household node.
        if any(index in structural_nodes for index in group):
            continue
        mean_score = sum(scores[index] for index in group) / len(group)
        if mean_score >= config.ring_threshold:
            ring_candidates.append(("risk_community", group, mean_score))

    ring_candidates.sort(key=lambda item: (item[1][0], item[0]))
    rings: list[dict[str, Any]] = []
    assigned: set[int] = set()
    for method, group, mean_score in ring_candidates:
        # Structural groups and communities are disjoint by construction; retain
        # this guard so future extensions cannot assign an application twice.
        members = [index for index in group if index not in assigned]
        if len(members) < config.min_ring_size:
            continue
        ring_label = f"G{members[0]:05d}"
        for index in members:
            ring_ids[index] = ring_label
            assigned.add(index)
        rings.append(
            {
                "ring_id": ring_label,
                "method": method,
                "size": len(members),
                "mean_score": round(mean_score, 6),
                "density": round(float(nx.density(graph.subgraph(members))), 6),
                "application_ids": [
                    str(working_rows[index].get("application_id", index))
                    for index in members
                ],
            }
        )

    for index, row in enumerate(working_rows):
        contribution = risk_contributions[index]
        top_signals = [
            name
            for name, value in sorted(
                contribution.items(), key=lambda item: (-item[1], item[0])
            )
            if value > 0.015
        ][:5]
        explanations[index] = {
            "application_id": str(row.get("application_id", index)),
            "fraud_score": round(scores[index], 6),
            "ring_id": ring_ids[index],
            "component_size": component_sizes.get(index, 1),
            "community_size": community_size_by_node.get(index, 1),
            "community_density": round(community_densities.get(index, 0.0), 6),
            "weighted_degree": round(
                float(graph_features[index].get("weighted_degree", 0.0)), 6
            ),
            "peer_count": int(graph_features[index].get("peer_count", 0)),
            "relation_count": int(graph_features[index].get("relation_count", 0)),
            "shared_device_degree": degrees["device_id"][index],
            "shared_sim_degree": degrees["sim_hash"][index],
            "shared_payout_degree": degrees["payout_account_hash"][index],
            "entity_type_diversity": entity_type_diversity[index],
            "in_two_core": index in two_core_nodes,
            "local_clustering": round(float(clustering.get(index, 0.0)), 6),
            "temporal_neighbours_24h": temporal_24h[index],
            "temporal_neighbours_72h": temporal_72h[index],
            "payout_burst_72h": bursts["payout_account_hash"][index],
            "risk_contributions": {
                key: round(value, 6) for key, value in contribution.items()
            },
            "top_signals": top_signals,
        }

    diagnostics = {
        "applications": len(rows),
        "graph_edges": graph.number_of_edges(),
        "connected_components": nx.number_connected_components(graph),
        "communities": len(groups),
        "candidate_rings": len(rings),
        "structural_core_rings": sum(
            1 for item in rings if item["method"] == "multi_relational_core"
        ),
        "community_rings": sum(
            1 for item in rings if item["method"] == "risk_community"
        ),
        "invalid_timestamps": invalid_timestamps,
        "missing_entities": missing_entities,
    }
    return {
        "scores": scores,
        "ring_ids": ring_ids,
        "explanations": explanations,
        "rings": rings,
        "diagnostics": diagnostics,
    }


def score_applications(
    rows: list[dict[str, Any]],
    config: DetectorConfig | None = None,
) -> tuple[list[float], list[str]]:
    """Backward-compatible PS-02 interface: return ``(scores, ring_ids)``."""
    result = score_applications_detailed(rows, config=config)
    return result["scores"], result["ring_ids"]
