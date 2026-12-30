"""PS-02 V5 Camouflage-Resistant Fraud Ring Detector (V4 graph engine + V5 timing rules: burst, household, tightened merge).

Implements:
  1. FRAUDAR-style column-weighted bipartite greedy peeling (Hooi et al., KDD 2016)
     using 1 / log(deg + c) weights on the application-entity bipartite graph.
  2. Leiden-style community refinement (Traag et al., 2019): uses leidenalg if installed,
     otherwise applies Louvain + strict internal connected-component refinement so no
     predicted community is ever disconnected.
  3. Post-clustering ring-merging pass for fragmented rings (merges fuzzy-identity / lockstep
     pods sharing the same PIN code within a tight 72h burst window).
  4. Strict ring confidence threshold & benign household filter.
  5. Smooth tie-breaking across all rows (avoids piling honest rows on exact 0.0).
  6. IncrementalFraudScorer for real-time per-application pre-disbursal scoring within an
     explicit latency budget (< 15 ms P99 per application; < 2.0 s batch for 5,000 rows).

Deterministic, CPU-only, zero pretrained weights, never reads labels or audit metadata.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import heapq
from itertools import combinations
import math
import time

import networkx as nx
import numpy as np

from .entity_resolution import names_fuzzy_match, norm_name_tokens
from .graph_builder import BRANCH_MIN_APPS, FRAUDAR_C, REL_ALPHA, build_graph_with_context, parse_dob_ord, parse_ts_epoch
from .ring_refiner import DEFAULT_POLICY, RingPolicy, refine_rings


def fraudar_bipartite_peeling(n_apps: int, ent_groups: dict, entity_info: dict) -> np.ndarray:
    """FRAUDAR-inspired column-weighted greedy peeling on the application-entity bipartite graph.

    Assigns each application a camouflage-resistant dense-block suspiciousness score in [0, 1]
    based on the maximum average weighted bipartite density achieved when it is peeled.
    """
    if n_apps == 0:
        return np.array([], dtype=float)

    # Build sparse adjacency between apps and active (non-benign-kiosk) shared entities
    app_ents = [[] for _ in range(n_apps)]
    ent_apps = []
    ent_w = []
    eid = 0
    for field, groups in ent_groups.items():
        alpha = REL_ALPHA[field]
        for val, members in groups.items():
            deg = len(members)
            if deg < 2:
                continue
            info = entity_info.get((field, val), {})
            if info.get("is_kiosk") or info.get("same_person") or info.get("is_recycled_sim"):
                continue
            w = alpha / math.log(deg + FRAUDAR_C)
            if info.get("is_family"):
                w *= 0.25
            ent_apps.append(members)
            ent_w.append(w)
            for a in members:
                app_ents[a].append(eid)
            eid += 1

    active_apps = [a for a in range(n_apps) if app_ents[a]]
    if not active_apps:
        return np.zeros(n_apps, dtype=float)

    # Greedy min-priority peeling over active apps
    alive_app = [False] * n_apps
    for a in active_apps:
        alive_app[a] = True
    ent_alive_cnt = [len(ms) for ms in ent_apps]
    app_deg_w = [sum(ent_w[e] for e in app_ents[a]) for a in range(n_apps)]
    total_w = sum(app_deg_w[a] for a in active_apps)
    n_alive = len(active_apps)

    heap = [(app_deg_w[a], a) for a in active_apps]
    heapq.heapify(heap)
    peel_density = np.zeros(n_apps, dtype=float)

    while n_alive > 0 and heap:
        w_cur, u = heapq.heappop(heap)
        if not alive_app[u]:
            continue
        if abs(w_cur - app_deg_w[u]) > 1e-9:
            continue
        avg_dens = total_w / max(1, n_alive)
        peel_density[u] = avg_dens
        alive_app[u] = False
        n_alive -= 1
        total_w -= app_deg_w[u]
        for e in app_ents[u]:
            ent_alive_cnt[e] -= 1
            if ent_alive_cnt[e] == 1:
                # Remaining single app on this entity loses its shared-entity contribution
                for v in ent_apps[e]:
                    if alive_app[v]:
                        app_deg_w[v] = max(0.0, app_deg_w[v] - ent_w[e])
                        total_w = max(0.0, total_w - ent_w[e])
                        heapq.heappush(heap, (app_deg_w[v], v))

    max_d = float(peel_density.max())
    if max_d > 1e-9:
        peel_density = np.clip(peel_density / max(max_d, 2.5), 0.0, 1.0)
    return peel_density


def _leiden_refine_communities(sub: nx.Graph, resolution: float = 1.15):
    """Leiden-style community partitioning: guarantees every output community is internally connected.

    Uses leidenalg + igraph automatically when installed; otherwise runs deterministic Louvain
    followed by Traag et al. (2019)-inspired connected-component refinement.
    """
    try:
        import igraph as ig
        import leidenalg
        nodes = sorted(sub.nodes())
        idx_map = {u: i for i, u in enumerate(nodes)}
        edges = [(idx_map[u], idx_map[v]) for u, v in sub.edges()]
        weights = [float(sub[u][v].get("weight", 1.0)) for u, v in sub.edges()]
        g_ig = ig.Graph(n=len(nodes), edges=edges, directed=False)
        part = leidenalg.find_partition(
            g_ig, leidenalg.RBConfigurationVertexPartition,
            weights=weights, resolution_parameter=resolution, seed=42,
        )
        return [sorted(nodes[i] for i in comm) for comm in part if len(comm) >= 2]
    except Exception:
        comms = nx.community.louvain_communities(sub, weight="weight", seed=42, resolution=resolution)
        refined = []
        for cm in comms:
            # Refinement pass: split any disconnected Louvain community into connected sub-communities
            for cc in nx.connected_components(sub.subgraph(cm)):
                if len(cc) >= 2:
                    refined.append(sorted(cc))
        return refined


MERGE_OVERLAP_GAP_HRS = 6.0     # pods whose activity windows touch (<= 6h apart) can merge on PIN alone
MERGE_MAX_GAP_HRS = 72.0        # pods further apart need corroborating evidence (shared IFSC branch)


def _merge_fragmented_rings(clusters, features, pins, ts_sec, ifscs=None):
    """Post-clustering ring-merging pass: stitches fragmented fuzzy-identity/lockstep pods
    that share the same PIN code.

    V5 tightening: two pods merge only if their activity windows overlap / sit within 6 hours of
    each other, or (within 72 hours) they also share an IFSC branch. PIN + time alone used to merge
    two unrelated rings that happened to pick the same PIN a day apart.
    """
    if len(clusters) < 2:
        return clusters

    parent = list(range(len(clusters)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pin_buckets = defaultdict(list)
    for idx, members in enumerate(clusters):
        fuzzy_cnt = sum(1 for i in members if features[i]["fuzzy_deg"] >= 1)
        if len(members) >= 3 and fuzzy_cnt >= max(2, int(0.45 * len(members))):
            top_pin, top_cnt = Counter(pins[i] for i in members).most_common(1)[0]
            if top_cnt >= 0.65 * len(members):
                m_ts = ts_sec[members]
                ifsc_set = {ifscs[i] for i in members} if ifscs is not None else set()
                pin_buckets[top_pin].append((float(m_ts.min()), float(m_ts.max()), ifsc_set, idx))

    for pin, items in pin_buckets.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda x: x[0])
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                a_lo, a_hi, a_ifsc, a_idx = items[a]
                b_lo, b_hi, b_ifsc, b_idx = items[b]
                gap_hrs = max(0.0, max(a_lo, b_lo) - min(a_hi, b_hi)) / 3600.0
                if gap_hrs <= MERGE_OVERLAP_GAP_HRS or (
                    gap_hrs <= MERGE_MAX_GAP_HRS and (a_ifsc & b_ifsc)
                ):
                    parent[find(b_idx)] = find(a_idx)

    merged_map = defaultdict(list)
    for idx, members in enumerate(clusters):
        merged_map[find(idx)].extend(members)
    return [sorted(set(ms)) for ms in merged_map.values()]


# ---------------------------------------------------------------------------
# V5 cluster-level timing rules
# ---------------------------------------------------------------------------
BURST_SPAN_HRS = 3.0          # a small cluster whose every application lands inside 3 hours is a burst
BURST_MAX_SIZE = 12
HOUSEHOLD_MAX_SIZE = 5
HOUSEHOLD_MIN_MEDIAN_GAP_HRS = 2.0
REPEAT_BORROWER_MIN_GAP_HRS = 72.0


POD_MIN_COUNT = 3             # three or more look-alike pods are needed before they count as one operation
POD_MAX_SIZE = 6
POD_MAX_GAP_HRS = 48.0


def _join_identifier_pods(clusters, rows, lasts, pins, ts_sec):
    """Join small groups of strangers that each re-use the same kind of identifier in one PIN within days.

    One phone used by three strangers is weak evidence. Several such phones in one PIN in the same few
    days is a rotating device pool. Families (one surname) and single web-terminal sessions do not count.
    """
    fields = ("device_id", "sim_hash", "payout_account_hash")
    buckets = defaultdict(list)
    for idx, members in enumerate(clusters):
        if not 3 <= len(members) <= POD_MAX_SIZE:
            continue
        if len({pins[i] for i in members}) != 1 or len({lasts[i] for i in members}) < 2:
            continue
        shared = [f for f in fields if len({rows[i][f] for i in members}) == 1]
        unique = [f for f in fields if len({rows[i][f] for i in members}) == len(members)]
        if len(shared) != 1 or len(unique) != 2:
            continue
        if shared[0] == "device_id" and all(str(rows[i]["channel"]).strip().lower() == "web" for i in members):
            continue
        buckets[(pins[members[0]], shared[0])].append((float(ts_sec[members].min()), float(ts_sec[members].max()), idx))

    used, joined = set(), []
    for key in sorted(buckets):
        run = []
        for lo, hi, idx in sorted(buckets[key]) + [(float("inf"), float("inf"), -1)]:
            if run and lo - max(h for _, h, _ in run) > POD_MAX_GAP_HRS * 3600:
                if len(run) >= POD_MIN_COUNT:
                    used.update(k for _, _, k in run)
                    joined.append(sorted(i for _, _, k in run for i in clusters[k]))
                run = []
            run.append((lo, hi, idx))
    return [c for k, c in enumerate(clusters) if k not in used] + joined


def _cluster_timing(members, ts_sec):
    """Return (span_hours, median consecutive gap hours) for a cluster."""
    t = np.sort(ts_sec[members].astype(float))
    span_hrs = float((t[-1] - t[0]) / 3600.0) if len(t) else 0.0
    gaps = np.diff(t) / 3600.0
    med_gap = float(np.median(gaps)) if len(gaps) else 0.0
    return span_hrs, med_gap


def _clone_pairs(members, name_toks, dob_ord, ts_sec):
    """Pairs inside the cluster that look like the same person (fuzzy name + DOB within 35 days).

    Returns (n_clone_pairs, n_clone_pairs_close_in_time). A clone pair applying >= 72 hours apart
    is the honest repeat-borrower pattern; clone pairs minutes apart are identity mutation.
    """
    total = close = 0
    for a, b in combinations(members, 2):
        if abs(int(dob_ord[a]) - int(dob_ord[b])) > 35:
            continue
        fa, la = name_toks[a]
        fb, lb = name_toks[b]
        if names_fuzzy_match(fa, la, fb, lb) >= 0.80:
            total += 1
            if abs(float(ts_sec[a]) - float(ts_sec[b])) < REPEAT_BORROWER_MIN_GAP_HRS * 3600:
                close += 1
    return total, close


def _is_household(members, rows, name_toks, dob_ord, ts_sec, pins):
    """Honest household: a few distinct people with one surname, one PIN, own SIMs,
    applying hours or days apart (not minutes).

    Distinct people = no same-person clone pairs except honest repeat applications >= 72h apart.
    A device farm re-using one identity with typo'd names fails the clone test; a farm using
    unrelated names fails the single-surname test; a burst fails the gap test.
    """
    size = len(members)
    if size < 2 or size > HOUSEHOLD_MAX_SIZE:
        return False
    if len({name_toks[i][1] for i in members}) != 1:
        return False
    if len({pins[i] for i in members}) != 1:
        return False
    if len({rows[i]["sim_hash"] for i in members}) != size:
        return False
    _, med_gap = _cluster_timing(members, ts_sec)
    if med_gap < HOUSEHOLD_MIN_MEDIAN_GAP_HRS:
        return False
    _, close_clones = _clone_pairs(members, name_toks, dob_ord, ts_sec)
    return close_clones == 0


def _is_burst(members, ts_sec, pins, channels):
    """Coordinated burst: 3-12 linked applications all inside 3 hours, plus a sign that one
    handset is being used for many people (several PIN codes, both Android and iOS, or >= 4 apps)."""
    size = len(members)
    if size < 3 or size > BURST_MAX_SIZE:
        return False
    span_hrs, _ = _cluster_timing(members, ts_sec)
    if span_hrs > BURST_SPAN_HRS:
        return False
    ch = {channels[i] for i in members}
    multi_pin = len({pins[i] for i in members}) >= 2
    os_conflict = "android" in ch and "ios" in ch
    return multi_pin or os_conflict or size >= 4


def extract_v4_features_and_rings(rows, policy: RingPolicy = DEFAULT_POLICY):
    """Run V4 detector pipeline and return (scores, ring_ids, feature_matrix, feature_names, ring_explanations)."""
    n = len(rows)
    if n == 0:
        return [], [], np.zeros((0, 20), dtype=float), [], []

    graph, features, aux = build_graph_with_context(rows)
    ts_sec = aux["ts_sec"]
    dob_ord = aux["dob_ord"]
    lasts = aux["lasts"]
    pins = aux["pins"]

    # 1. FRAUDAR column-weighted bipartite peeling
    fraudar_scores = fraudar_bipartite_peeling(n, aux["ent_groups"], aux["entity_info"])
    for i in range(n):
        features[i]["fraudar_score"] = float(fraudar_scores[i])

    # 2. Leiden-style community extraction on non-trivial connected components
    raw_clusters = []
    for comp in nx.connected_components(graph):
        c_list = sorted(comp)
        if len(c_list) < 2:
            continue
        if len(c_list) > 45:
            raw_clusters.extend(_leiden_refine_communities(graph.subgraph(c_list), resolution=1.15))
        else:
            raw_clusters.append(c_list)

    # 3. Ring-merging pass for fragmented fuzzy/lockstep pods
    ifscs = [str(r["ifsc"]) for r in rows]
    clusters = _merge_fragmented_rings(raw_clusters, features, pins, ts_sec, ifscs)
    clusters = _join_identifier_pods(clusters, rows, lasts, pins, ts_sec)
    branch_nodes = aux["branch_burst_nodes"]
    name_toks = [norm_name_tokens(r["name"]) for r in rows]
    channels = [str(r["channel"]) for r in rows]

    scores = np.zeros(n, dtype=float)
    ring_ids = [""] * n
    cluster_size_arr = np.ones(n, dtype=float)
    cluster_score_arr = np.zeros(n, dtype=float)
    cluster_span_arr = np.zeros(n, dtype=float)
    cluster_rel_arr = np.zeros(n, dtype=float)
    ring_explanations = []
    ring_counter = 0

    for members in sorted(clusters, key=lambda c: c[0]):
        size = len(members)
        m_ts = ts_sec[members]
        span_days = float((m_ts.max() - m_ts.min()) / 86400.0)
        u_last = len({lasts[i] for i in members})

        max_pay_deg = max(features[i]["clean_pay_deg"] for i in members)
        max_sim_deg = max(features[i]["clean_sim_deg"] for i in members)
        max_dev_deg = max(features[i]["clean_dev_deg"] for i in members)
        fuzzy_nodes = sum(1 for i in members if features[i]["fuzzy_deg"] >= 1)
        family_nodes = sum(1 for i in members if features[i]["family_flag"] == 1)
        avg_48h = float(np.mean([features[i]["nbrs_48h"] for i in members]))
        avg_fraudar = float(np.mean([features[i]["fraudar_score"] for i in members]))

        sub = graph.subgraph(members)
        all_rels = set()
        for _, _, d in sub.edges(data=True):
            all_rels.update(d.get("rel_types", set()))

        dob_diffs = [abs(int(dob_ord[a]) - int(dob_ord[b])) for a, b in combinations(members, 2)] if size <= 4 else [0]
        is_benign_family = (
            size <= 3
            and fuzzy_nodes == 0
            and max_sim_deg == 0
            and (
                (u_last == 1 and min(dob_diffs) >= 180 and span_days >= 1.5)
                or (family_nodes >= size - 1 and len(all_rels) == 1)
            )
        )
        is_small_benign = (size == 2 and fuzzy_nodes == 0 and avg_48h < 1.0)
        # V5: timing-aware household and burst rules
        is_household = _is_household(members, rows, name_toks, dob_ord, ts_sec, pins)
        is_burst = (not is_household) and _is_burst(members, ts_sec, pins, channels)
        is_benign_family = is_benign_family or is_household

        if is_benign_family:
            c_score = 0.05 + 0.015 * (size - 2)
            is_ring = False
        elif is_small_benign:
            c_score = 0.08
            is_ring = False
        else:
            s_size = min(1.0, math.log1p(size) / math.log1p(25.0))
            s_pay = min(1.0, max_pay_deg / 5.0)
            s_sim = min(1.0, max_sim_deg / 3.0)
            s_dev = min(1.0, max_dev_deg / 5.0)
            s_fuzzy = min(1.0, fuzzy_nodes / max(1.0, 0.5 * size))
            s_burst = min(1.0, avg_48h / 4.0)
            s_rel = min(1.0, len(all_rels) / 3.0)

            c_score = (
                0.24 * s_size
                + 0.19 * s_pay
                + 0.13 * s_sim
                + 0.09 * s_dev
                + 0.13 * s_fuzzy
                + 0.07 * s_burst
                + 0.05 * s_rel
                + 0.10 * avg_fraudar
            )
            # Stricter ring confidence threshold
            is_ring = (
                size >= 3
                and c_score >= 0.24
                and (
                    size >= 4
                    or max_pay_deg >= 2
                    or max_sim_deg >= 2
                    or fuzzy_nodes >= 2
                    or len(all_rels) >= 2
                    or avg_48h >= 1.5
                )
            )
            if is_burst:
                # A tight multi-person burst on shared identifiers is strong evidence on its own,
                # even with one relation type and no FRAUDAR density (e.g. one phone, fresh SIMs).
                c_score = max(c_score, 0.34 + 0.02 * min(size - 3, 5))
                is_ring = True

            if sum(1 for i in members if i in branch_nodes) >= max(BRANCH_MIN_APPS, 0.5 * size):
                c_score = max(c_score, 0.34)
                is_ring = True

        if is_ring:
            ring_counter += 1
            rid = f"R{ring_counter:04d}"
            for i in members:
                ring_ids[i] = rid
            # Plain-language reasons for Ring View
            reasons = []
            u_pay = len({rows[i]["payout_account_hash"] for i in members})
            u_dev = len({rows[i]["device_id"] for i in members})
            u_sim = len({rows[i]["sim_hash"] for i in members})
            if u_pay < size:
                reasons.append(f"Shared payout accounts: {size} applications funnel into {u_pay} payout account(s).")
            if u_sim < size:
                reasons.append(f"Shared SIM identifiers: {size} applications reuse {u_sim} SIM hash(es).")
            if u_dev < size:
                reasons.append(f"Shared handsets: {size} applications originate from {u_dev} device(s).")
            if fuzzy_nodes >= 2:
                reasons.append(f"Fuzzy identity mutations: {fuzzy_nodes} applications match closely on name + DOB.")
            if any(i in branch_nodes for i in members):
                reasons.append("Bank-branch burst: unusually many applications paid to one branch within 3 hours.")
            if span_days <= 1.0:
                reasons.append(f"Tight coordinated burst: all {size} applications arrived within {span_days * 24:.1f} hours.")
            ring_explanations.append({
                "ring_id": rid,
                "size": size,
                "risk_score": round(float(c_score), 4),
                "exposure_inr": int(sum(int(float(rows[i]["amount"])) for i in members)),
                "span_days": round(span_days, 2),
                "reasons": reasons[:3],
                "member_indices": members,
            })

        for i in members:
            cluster_size_arr[i] = float(size)
            cluster_score_arr[i] = float(c_score)
            cluster_span_arr[i] = span_days
            cluster_rel_arr[i] = float(len(all_rels))
            node_local = min(1.0, (
                0.30 * min(1.0, features[i]["weighted_degree"] / 10.0)
                + 0.25 * min(1.0, features[i]["clean_pay_deg"] / 4.0)
                + 0.20 * min(1.0, features[i]["fuzzy_deg"] / 3.0)
                + 0.15 * min(1.0, features[i]["nbrs_48h"] / 5.0)
                + 0.10 * features[i]["fraudar_score"]
            ))
            scores[i] = float(np.clip(0.72 * c_score + 0.28 * node_local, 0.0, 1.0))

    # 4. Smooth tie-breaking across honest/isolated rows (avoids piling everyone on exact 0.0)
    pin_counts = Counter(pins)
    max_pin_c = max(pin_counts.values()) if pin_counts else 1
    for i in range(n):
        if scores[i] == 0.0:
            amt_norm = min(1.0, float(rows[i]["amount"]) / 50000.0)
            pin_dens = pin_counts[pins[i]] / max_pin_c
            base_tiny = 0.018 if features[i]["kiosk_flag"] else (0.010 if features[i]["repeat_flag"] else 0.0005)
            scores[i] = float(round(base_tiny + 0.004 * amt_norm + 0.003 * pin_dens, 6))

    feat_names = [
        "clean_dev_deg", "clean_sim_deg", "clean_pay_deg", "fuzzy_deg",
        "kiosk_flag", "repeat_flag", "family_flag",
        "nbrs_48h", "nbrs_7d", "nbrs_30d", "log_min_gap_hrs",
        "weighted_degree", "relation_count", "multi_rel_edges", "peer_count",
        "fraudar_score", "cluster_size", "cluster_score", "cluster_span_days", "cluster_rel_types",
    ]
    X = np.zeros((n, len(feat_names)), dtype=float)
    for i, f in enumerate(features):
        X[i] = [
            f["clean_dev_deg"], f["clean_sim_deg"], f["clean_pay_deg"], f["fuzzy_deg"],
            f["kiosk_flag"], f["repeat_flag"], f["family_flag"],
            f["nbrs_48h"], f["nbrs_7d"], f["nbrs_30d"], math.log1p(min(f["min_gap_hrs"], 2400.0)),
            f["weighted_degree"], f["relation_count"], f["multi_rel_edges"], f["peer_count"],
            f["fraudar_score"], cluster_size_arr[i], cluster_score_arr[i], cluster_span_arr[i], cluster_rel_arr[i],
        ]

    # 5. Ring-membership refinement (changes ring_id only; scores above are final)
    ring_ids, ring_explanations = refine_rings(rows, graph, ring_explanations, policy)

    return scores.tolist(), ring_ids, X, feat_names, ring_explanations


def score_applications(rows, policy: RingPolicy = DEFAULT_POLICY):
    """Official PS-02 entry point used by run.py."""
    scores, ring_ids, _, _, _ = extract_v4_features_and_rings(rows, policy)
    return scores, ring_ids


class IncrementalFraudScorer:
    """Real-time pre-disbursal per-application scorer (latency budget: < 15 ms P99 per application).

    Maintains O(1)-lookup entity indices and scores each incoming application using strictly
    past/present state (zero future-data leakage).
    """

    def __init__(self) -> None:
        self._ent_history = {
            "device_id": defaultdict(list),
            "sim_hash": defaultdict(list),
            "payout_account_hash": defaultdict(list),
        }
        self._pin_history = defaultdict(list)

    def score_one(self, row: dict) -> float:
        ts = parse_ts_epoch(row["ts"])
        dob = parse_dob_ord(row["dob"])
        f_tok, l_tok = norm_name_tokens(row["name"])
        pin = str(row["pin_code"])

        pay_hits = self._ent_history["payout_account_hash"][str(row["payout_account_hash"])]
        sim_hits = self._ent_history["sim_hash"][str(row["sim_hash"])]
        dev_hits = self._ent_history["device_id"][str(row["device_id"])]

        recent_48h = sum(1 for h_ts, _ in pay_hits + sim_hits + dev_hits if 0 <= ts - h_ts <= 48 * 3600)
        fuzzy_hits = 0
        for h_ts, h_dob, h_f, h_l in self._pin_history[pin][-60:]:
            if abs(dob - h_dob) <= 35 and names_fuzzy_match(f_tok, l_tok, h_f, h_l) >= 0.80:
                fuzzy_hits += 1

        score = min(1.0, (
            0.35 * min(1.0, len(pay_hits) / 4.0)
            + 0.25 * min(1.0, len(sim_hits) / 3.0)
            + 0.15 * min(1.0, len(dev_hits) / 6.0)
            + 0.15 * min(1.0, fuzzy_hits / 3.0)
            + 0.10 * min(1.0, recent_48h / 4.0)
        ))
        if score == 0.0:
            score = round(0.0005 + 0.004 * min(1.0, float(row["amount"]) / 50000.0), 6)

        for field in self._ent_history:
            self._ent_history[field][str(row[field])].append((ts, row["channel"]))
        self._pin_history[pin].append((ts, dob, f_tok, l_tok))
        return float(score)

    def benchmark_stream(self, rows) -> dict:
        ordered = sorted(rows, key=lambda r: r["ts"])
        latencies_ms = []
        for r in ordered:
            t0 = time.perf_counter()
            self.score_one(r)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(latencies_ms, dtype=float)
        return {
            "n_apps": len(ordered),
            "mean_ms": round(float(arr.mean()), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "p99_ms": round(float(np.percentile(arr, 99)), 4),
            "max_ms": round(float(arr.max()), 4),
            "total_s": round(float(arr.sum() / 1000.0), 4),
            "budget_p99_ms": 15.0,
            "within_budget": bool(np.percentile(arr, 99) < 15.0),
        }
