"""Build a deterministic application-to-entity graph for PS-02 inference.

Only the public applications.csv fields are used. Ground-truth labels and audit
metadata are deliberately not imported here.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import math

import networkx as nx

ENTITY_FIELDS = ("device_id", "sim_hash", "payout_account_hash")


def build_graph(rows):
    """Return an application graph and per-node structural features.

    Two applications are connected when they share an opaque entity. Rare
    entities contribute more evidence than high-degree entities. Multiple
    independent shared entity types strengthen an edge.
    """
    graph = nx.Graph()
    graph.add_nodes_from(range(len(rows)))
    features = [
        {"shared_device_degree": 0, "shared_sim_degree": 0,
         "shared_payout_degree": 0, "weighted_degree": 0.0,
         "relation_count": 0, "peer_count": 0}
        for _ in rows
    ]
    pair_relations = defaultdict(dict)
    pair_weight = defaultdict(float)

    for field in ENTITY_FIELDS:
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[str(row[field])].append(i)
        feature_key = {
            "device_id": "shared_device_degree",
            "sim_hash": "shared_sim_degree",
            "payout_account_hash": "shared_payout_degree",
        }[field]
        for members in groups.values():
            degree = len(members)
            if degree < 2:
                continue
            for i in members:
                features[i][feature_key] = max(features[i][feature_key], degree - 1)
            # Inverse-frequency weighting reduces the influence of common
            # household, kiosk, or other high-degree shared entities.
            weight = 1.0 / math.log2(degree + 1.0)
            for i, j in combinations(members, 2):
                key = (i, j) if i < j else (j, i)
                pair_relations[key][field] = True
                pair_weight[key] += weight

    for (i, j), rels in pair_relations.items():
        relation_count = len(rels)
        # Agreement across distinct entity types is stronger than a single
        # shared identifier. This remains explainable and deterministic.
        weight = pair_weight[(i, j)] + 0.45 * max(0, relation_count - 1)
        graph.add_edge(i, j, weight=weight, relations=relation_count)
        features[i]["weighted_degree"] += weight
        features[j]["weighted_degree"] += weight
        features[i]["relation_count"] += relation_count
        features[j]["relation_count"] += relation_count
        features[i]["peer_count"] += 1
        features[j]["peer_count"] += 1

    for f in features:
        f["max_entity_degree"] = max(
            f["shared_device_degree"], f["shared_sim_degree"],
            f["shared_payout_degree"]
        )
    return graph, features
