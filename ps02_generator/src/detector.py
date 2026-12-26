"""Explainable graph-based PS-02 scoring and ring candidate generation."""
from __future__ import annotations

import networkx as nx

from .graph_builder import build_graph


def score_applications(rows):
    """Return deterministic scores and connected-component ring candidates.

    The graph uses only the public application fields. No labels or audit files
    are loaded during inference. Component size is a deliberately simple,
    transparent risk signal; weighted graph features are retained for future
    calibration and diagnostics.
    """
    graph, features = build_graph(rows)
    n = len(rows)
    scores = [0.0] * n
    ring_ids = [""] * n

    components = [sorted(c) for c in nx.connected_components(graph)]
    components.sort(key=lambda c: c[0] if c else -1)
    for members in components:
        size = len(members)
        # Smooth component-size score, capped to the official [0, 1] range.
        score = min(1.0, max(0.0, (size - 1) / 10.0))
        for i in members:
            scores[i] = score
        if size >= 3:
            ring = f"G{members[0]:05d}"
            for i in members:
                ring_ids[i] = ring

    return scores, ring_ids
