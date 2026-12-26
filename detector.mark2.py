"""Explainable graph-based PS-02 scoring and ring candidate generation."""
from __future__ import annotations

import math
from typing import Any

import networkx as nx

from .graph_builder import build_graph


def _to_undirected_weighted(graph: Any) -> nx.Graph:
    """Convert Graph/DiGraph/MultiGraph into a simple weighted undirected Graph."""
    undirected = nx.Graph()
    if graph is None:
        return undirected

    for node, attrs in graph.nodes(data=True):
        undirected.add_node(node, **(attrs or {}))

    if graph.is_multigraph():
        iterator = graph.edges(keys=True, data=True)
        for u, v, _k, attrs in iterator:
            if u == v:
                continue
            w = float((attrs or {}).get("weight", 1.0))
            if w <= 0.0:
                continue
            if undirected.has_edge(u, v):
                undirected[u][v]["weight"] += w
            else:
                undirected.add_edge(u, v, weight=w)
    else:
        for u, v, attrs in graph.edges(data=True):
            if u == v:
                continue
            w = float((attrs or {}).get("weight", 1.0))
            if w <= 0.0:
                continue
            if undirected.has_edge(u, v):
                undirected[u][v]["weight"] = max(undirected[u][v]["weight"], w)
            else:
                undirected.add_edge(u, v, weight=w)

    return undirected


def _extract_node_feature_map(
    features: Any, rows: list[dict[str, Any]], graph: nx.Graph
) -> dict[Any, dict[str, float]]:
    """Normalize optional features container into {node: {metric: float}}."""
    feat_map: dict[Any, dict[str, float]] = {}
    if features is None:
        return feat_map

    if hasattr(features, "to_dict") and hasattr(features, "index"):
        try:
            records = features.to_dict(orient="index")
            for k, v in records.items():
                if isinstance(v, dict):
                    feat_map[k] = {
                        str(mk): float(mv)
                        for mk, mv in v.items()
                        if isinstance(mv, (int, float)) and math.isfinite(float(mv))
                    }
            return feat_map
        except Exception:
            pass

    if isinstance(features, dict) and features:
        first_val = next(iter(features.values()))
        if isinstance(first_val, dict):
            for k, v in features.items():
                feat_map[k] = {
                    str(mk): float(mv)
                    for mk, mv in v.items()
                    if isinstance(mv, (int, float)) and math.isfinite(float(mv))
                }
            return feat_map
        if isinstance(first_val, (list, tuple)):
            app_ids = [r.get("application_id") for r in rows]
            for idx in range(len(rows)):
                node_key = idx if idx in graph else app_ids[idx]
                row_feats: dict[str, float] = {}
                for fname, vals in features.items():
                    if idx < len(vals):
                        val = vals[idx]
                        if isinstance(val, (int, float)) and math.isfinite(float(val)):
                            row_feats[str(fname)] = float(val)
                feat_map[node_key] = row_feats
            return feat_map

    if isinstance(features, (list, tuple)):
        app_ids = [r.get("application_id") for r in rows]
        for idx, item in enumerate(features):
            if isinstance(item, dict):
                node_key = idx if idx in graph else app_ids[idx]
                feat_map[node_key] = {
                    str(mk): float(mv)
                    for mk, mv in item.items()
                    if isinstance(mv, (int, float)) and math.isfinite(float(mv))
                }

    return feat_map


def _map_nodes_to_row_indices(graph: nx.Graph, rows: list[dict[str, Any]]) -> dict[Any, int]:
    """Map graph node identifiers to 0..n-1 row indices."""
    n = len(rows)
    app_id_to_idx = {
        str(r["application_id"]): idx
        for idx, r in enumerate(rows)
        if "application_id" in r
    }
    node_to_idx: dict[Any, int] = {}
    for node in graph.nodes():
        if isinstance(node, int) and 0 <= node < n:
            node_to_idx[node] = node
        elif str(node) in app_id_to_idx:
            node_to_idx[node] = app_id_to_idx[str(node)]
    return node_to_idx


def _dampened_subgraph(sub: nx.Graph, hub_quantile_deg: int = 25) -> nx.Graph:
    """Return a hub-damped copy of a component to avoid mega-kiosk over-merging."""
    damp = nx.Graph()
    for node, attrs in sub.nodes(data=True):
        damp.add_node(node, **(attrs or {}))

    deg = dict(sub.degree())
    for u, v, attrs in sub.edges(data=True):
        w = float((attrs or {}).get("weight", 1.0))
        du = max(1, deg.get(u, 1))
        dv = max(1, deg.get(v, 1))
        hub_penalty = 1.0 / (
            1.0 + 0.15 * max(0, du - hub_quantile_deg) + 0.15 * max(0, dv - hub_quantile_deg)
        )
        eff_w = w * hub_penalty
        if eff_w >= 0.15:
            damp.add_edge(u, v, weight=eff_w)
    return damp


def _extract_subclusters(
    sub: nx.Graph, min_ring_size: int = 3, max_ring_size: int = 120
) -> list[list[Any]]:
    """Split oversized or hub-bridged components into coherent ring candidates."""
    nodes = sorted(sub.nodes(), key=lambda x: str(x))
    if len(nodes) < min_ring_size:
        return []

    if len(nodes) <= max_ring_size and nx.density(sub) >= 0.12:
        return [nodes]

    damp = _dampened_subgraph(sub)
    try:
        comms = nx.community.greedy_modularity_communities(damp, weight="weight")
        raw_groups = [sorted(c, key=lambda x: str(x)) for c in comms if len(c) >= min_ring_size]
    except Exception:
        raw_groups = [
            sorted(c, key=lambda x: str(x))
            for c in nx.connected_components(damp)
            if len(c) >= min_ring_size
        ]

    if not raw_groups:
        raw_groups = [nodes]

    clusters: list[list[Any]] = []
    for grp in raw_groups:
        if len(grp) <= max_ring_size:
            clusters.append(grp)
        else:
            g_sub = damp.subgraph(grp)
            strength = sorted(
                grp,
                key=lambda u: (
                    -sum(d.get("weight", 1.0) for _, _, d in g_sub.edges(u, data=True)),
                    str(u),
                ),
            )
            clusters.append(sorted(strength[:max_ring_size], key=lambda x: str(x)))
    return clusters


def _normalized_feature_risk(fdict: dict[str, float]) -> float:
    """Bounded [0, 1] anomaly signal from optional graph_builder node features."""
    if not fdict:
        return 0.0
    pos_keys = (
        "velocity_1h", "velocity_24h", "burst_score", "night_ratio",
        "payout_fan_in", "device_rotation", "sim_rotation", "name_sim_max",
        "anomaly_score", "risk_score",
    )
    neg_keys = ("kiosk_penalty", "hub_penalty", "household_penalty")

    pos_vals = [max(0.0, float(v)) for k, v in fdict.items() if any(p in k.lower() for p in pos_keys)]
    neg_vals = [max(0.0, float(v)) for k, v in fdict.items() if any(n in k.lower() for n in neg_keys)]

    pos_score = 1.0 - math.exp(-sum(pos_vals) / 3.0) if pos_vals else 0.0
    neg_score = min(0.6, sum(neg_vals) / 3.0) if neg_vals else 0.0
    return max(0.0, min(1.0, pos_score * (1.0 - neg_score)))


def score_applications(rows: list[dict[str, Any]]) -> tuple[list[float], list[str]]:
    """Return calibrated, deterministic fraud scores [0, 1] and pruned ring_ids."""
    n = len(rows)
    if n == 0:
        return [], []

    raw_graph, features = build_graph(rows)
    graph = _to_undirected_weighted(raw_graph)
    node_to_idx = _map_nodes_to_row_indices(graph, rows)
    feat_map = _extract_node_feature_map(features, rows, graph)

    scores = [0.0] * n
    ring_ids = [""] * n
    if graph.number_of_nodes() == 0:
        return scores, ring_ids

    weighted_deg = {
        u: sum(float(d.get("weight", 1.0)) for _, _, d in graph.edges(u, data=True))
        for u in graph.nodes()
    }
    raw_deg = dict(graph.degree())
    clustering = nx.clustering(graph, weight="weight")

    node_risk: dict[Any, float] = {}
    for node in graph.nodes():
        w_deg = weighted_deg.get(node, 0.0)
        deg = raw_deg.get(node, 0)
        clus = float(clustering.get(node, 0.0))
        feat_risk = _normalized_feature_risk(feat_map.get(node, {}))

        conn_signal = 1.0 - math.exp(-w_deg / 6.0)
        kiosk_damp = 1.0 / (1.0 + max(0, deg - 20) / 15.0)
        base = 0.40 * conn_signal * kiosk_damp + 0.25 * clus + 0.35 * feat_risk
        node_risk[node] = max(0.0, min(1.0, base))

    propagated_risk: dict[Any, float] = {}
    for node in graph.nodes():
        nbrs = list(graph.neighbors(node))
        if not nbrs:
            propagated_risk[node] = node_risk[node]
            continue
        weight_sum = 0.0
        weighted_nbr_risk = 0.0
        for v in nbrs:
            w = float(graph[node][v].get("weight", 1.0))
            dv = max(1, raw_deg.get(v, 1))
            eff_w = w / math.sqrt(dv)
            weight_sum += eff_w
            weighted_nbr_risk += eff_w * node_risk[v]
        nbr_mean = weighted_nbr_risk / weight_sum if weight_sum > 0 else 0.0
        propagated_risk[node] = 0.65 * node_risk[node] + 0.35 * nbr_mean

    components = sorted(
        (sorted(c, key=lambda x: str(x)) for c in nx.connected_components(graph)),
        key=lambda c: (node_to_idx.get(c[0], 10**9), str(c[0])),
    )

    candidate_rings: list[tuple[float, int, str, list[Any]]] = []
    for comp in components:
        sub = graph.subgraph(comp)
        for cluster in _extract_subclusters(sub):
            idxs = [node_to_idx[u] for u in cluster if u in node_to_idx]
            if len(idxs) < 3:
                continue
            density = nx.density(graph.subgraph(cluster))
            mean_risk = sum(propagated_risk.get(u, 0.0) for u in cluster) / len(cluster)
            if len(cluster) > 80 and density < 0.08:
                continue
            quality = 0.7 * mean_risk + 0.3 * density
            ring_label = f"R{min(idxs):05d}"
            candidate_rings.append((quality, -len(idxs), ring_label, cluster))

    candidate_rings.sort(key=lambda item: (-item[0], item[1], item[2]))
    assigned_nodes: set[Any] = set()
    cluster_risk_for_node: dict[Any, float] = {}

    for quality, _neg_size, ring_label, cluster in candidate_rings:
        overlap = sum(1 for u in cluster if u in assigned_nodes)
        if overlap / max(1, len(cluster)) > 0.5:
            continue
        kept = [u for u in cluster if u not in assigned_nodes]
        if len(kept) < 3:
            continue
        for u in kept:
            assigned_nodes.add(u)
            cluster_risk_for_node[u] = quality
            idx = node_to_idx.get(u)
            if idx is not None:
                ring_ids[idx] = ring_label

    for node, idx in node_to_idx.items():
        p_risk = propagated_risk.get(node, 0.0)
        c_risk = cluster_risk_for_node.get(node, 0.0)
        size_bonus = min(0.15, max(0.0, (raw_deg.get(node, 1) - 1) * 0.02))
        scores[idx] = max(0.0, min(1.0, 0.50 * p_risk + 0.35 * c_risk + size_bonus))

    return scores, ring_ids