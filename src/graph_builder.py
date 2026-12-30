"""PS-02 V4 Multi-Relational Graph, Temporal Intelligence & Camouflage-Filtering Builder.

Implements:
  - FRAUDAR-inspired inverse-log column weights: alpha_rel / log(degree + c) (c = 5.0).
  - Fellegi-Sunter Tier-2 Fuzzy Entity Resolution (src/entity_resolution.py) with TF rarity adjustment.
  - Multi-scale temporal neighborhood features (48h, 7d, 30d counts, min gap, span).
  - Hub-aware camouflage filtering inspired by CARE-GNN and GraphConsis (suppresses benign
    kiosks, honest repeat borrowers, and recycled SIMs from ring propagation).

Uses ONLY the 11 official applications.csv columns. Never reads labels or audit metadata.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import datetime as dt
from itertools import combinations
import math

import networkx as nx
import numpy as np

from .entity_resolution import (
    build_term_frequency_tables,
    fellegi_sunter_identity_score,
    names_fuzzy_match,
    norm_name_tokens,
)

ENTITY_FIELDS = ("device_id", "sim_hash", "payout_account_hash")
# FRAUDAR-inspired column weights: payout > sim > device, with damping constant c = 5.0
FRAUDAR_C = 5.0
REL_ALPHA = {
    "payout_account_hash": 3.0,
    "sim_hash": 2.0,
    "device_id": 1.6,
}


# Same person re-using a name and date of birth from a different PIN code.
CLONE_MAX_DOB_GAP_DAYS = 3
CLONE_MAX_TIME_GAP_DAYS = 14.0
CLONE_MIN_GROUP = 3

# Unusually many applications paid to one bank branch in a short time, relative to that branch's own rate.
BRANCH_WINDOW_HRS = 3.0
BRANCH_MIN_APPS = 5
BRANCH_MAX_P_VALUE = 1e-6


def _poisson_tail(k: int, mean: float) -> float:
    """P(X >= k) for a Poisson variable."""
    term = math.exp(-mean)
    below = 0.0
    for i in range(k):
        below += term
        term *= mean / (i + 1)
    return max(0.0, 1.0 - below)


def find_branch_bursts(ifscs, ts_sec):
    """Groups of applications to one IFSC that arrive far faster than that branch's normal rate."""
    by_branch = defaultdict(list)
    for i, code in enumerate(ifscs):
        by_branch[code].append(i)
    total_hrs = max(24.0, float(ts_sec.max() - ts_sec.min()) / 3600.0) if len(ts_sec) else 24.0
    bursts = []
    for code in sorted(by_branch):
        idx = sorted(by_branch[code], key=lambda i: ts_sec[i])
        start = 0
        while start + BRANCH_MIN_APPS <= len(idx):
            end = start
            while end < len(idx) and ts_sec[idx[end]] - ts_sec[idx[start]] <= BRANCH_WINDOW_HRS * 3600:
                end += 1
            size = end - start
            # Expected count from the rest of this branch's traffic, tripled for busy hours and days.
            mean = 3.0 * (len(idx) - size + 1) * BRANCH_WINDOW_HRS / total_hrs
            if size >= BRANCH_MIN_APPS and _poisson_tail(size, mean) <= BRANCH_MAX_P_VALUE:
                bursts.append(idx[start:end])
                start = end
            else:
                start += 1
    return bursts


def find_cross_pin_clones(firsts, lasts, dob_ord, pins, payouts, ts_sec, same_pin_links):
    """Pairs with near-identical name and date of birth but different PINs, kept only inside groups of 3+."""
    order = sorted(range(len(pins)), key=lambda i: (int(dob_ord[i]), i))
    pairs = []
    for a, i in enumerate(order):
        for j in order[a + 1:]:
            if int(dob_ord[j]) - int(dob_ord[i]) > CLONE_MAX_DOB_GAP_DAYS:
                break
            if pins[i] == pins[j] or abs(ts_sec[i] - ts_sec[j]) > CLONE_MAX_TIME_GAP_DAYS * 86400:
                continue
            if payouts[i] == payouts[j] and abs(ts_sec[i] - ts_sec[j]) >= 72 * 3600:
                continue
            if names_fuzzy_match(firsts[i], lasts[i], firsts[j], lasts[j]) >= 0.80:
                pairs.append((min(i, j), max(i, j)))
    groups = nx.Graph()
    groups.add_edges_from(pairs)
    groups.add_edges_from(p for p in same_pin_links if p[0] in groups or p[1] in groups)
    big = set().union(*(c for c in nx.connected_components(groups) if len(c) >= CLONE_MIN_GROUP))
    return [p for p in pairs if p[0] in big]


def parse_ts_epoch(ts_str: str) -> float:
    return dt.datetime.fromisoformat(str(ts_str).replace("Z", "+00:00")).replace(tzinfo=None).timestamp()


def parse_dob_ord(dob_str: str) -> int:
    return dt.date.fromisoformat(str(dob_str)).toordinal()


def build_graph_with_context(rows):
    """Build camouflage-filtered multi-relational graph, per-node features, and auxiliary context."""
    n = len(rows)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    if n == 0:
        return graph, [], {
            "ts_sec": np.array([], dtype=float),
            "dob_ord": np.array([], dtype=int),
            "lasts": [], "pins": [], "channels": [], "entity_info": {}, "ent_groups": {},
            "branch_burst_nodes": set(),
        }

    ts_sec = np.array([parse_ts_epoch(r["ts"]) for r in rows], dtype=float)
    dob_ord = np.array([parse_dob_ord(r["dob"]) for r in rows], dtype=int)
    channels = [str(r["channel"]).strip().lower() for r in rows]
    pins = [str(r["pin_code"]).strip() for r in rows]
    name_parts = [norm_name_tokens(str(r["name"])) for r in rows]
    firsts = [p[0] for p in name_parts]
    lasts = [p[1] for p in name_parts]
    last_tf, pin_tf = build_term_frequency_tables(lasts, pins)

    ent_groups = {field: defaultdict(list) for field in ENTITY_FIELDS}
    for i, r in enumerate(rows):
        for field in ENTITY_FIELDS:
            ent_groups[field][str(r[field])].append(i)

    # Profile every shared entity (benign hub & decoy identification)
    entity_info = {}
    for field, groups in ent_groups.items():
        for val, members in groups.items():
            deg = len(members)
            if deg < 2:
                continue
            m_ts = ts_sec[members]
            span_days = float((m_ts.max() - m_ts.min()) / 86400.0)
            m_sorted = np.sort(m_ts)
            diffs = np.diff(m_sorted)
            min_gap_hrs = float(np.min(diffs) / 3600.0)
            med_gap_days = float(np.median(diffs) / 86400.0)

            max_48h = 1
            left = 0
            for right in range(deg):
                while m_sorted[right] - m_sorted[left] > 48 * 3600:
                    left += 1
                if right - left + 1 > max_48h:
                    max_48h = right - left + 1

            u_dev = len({rows[i]["device_id"] for i in members})
            u_sim = len({rows[i]["sim_hash"] for i in members})
            u_pay = len({rows[i]["payout_account_hash"] for i in members})
            u_last = len({lasts[i] for i in members})
            web_ratio = sum(1 for i in members if channels[i] == "web") / deg

            fuzzy_in_ent = 0
            if deg <= 40:
                for a, b in combinations(members, 2):
                    if abs(int(dob_ord[a]) - int(dob_ord[b])) <= 35:
                        if names_fuzzy_match(firsts[a], lasts[a], firsts[b], lasts[b]) >= 0.80:
                            fuzzy_in_ent += 1

            # 1. Honest repeat borrower (same person re-applying >= 3 days apart)
            same_person = False
            if deg <= 3 and u_pay == 1 and (max(dob_ord[members]) - min(dob_ord[members])) <= 2:
                f0, l0 = firsts[members[0]], lasts[members[0]]
                if all(names_fuzzy_match(f0, l0, firsts[j], lasts[j]) >= 0.80 for j in members[1:]):
                    if min_gap_hrs >= 72.0:
                        same_person = True

            # 2. Benign assisted-service / CSC kiosk device
            is_kiosk = False
            if field == "device_id" and deg >= 3 and fuzzy_in_ent == 0:
                if (u_pay / deg) >= 0.85 and (u_sim / deg) >= 0.85:
                    if (span_days >= 18.0 and max_48h <= 2 and med_gap_days >= 3.0) or (
                        web_ratio >= 0.70 and span_days >= 12.0 and max_48h <= 3
                    ):
                        is_kiosk = True

            # 3. Benign family household (size 2-3, same surname, age gap >= 180d, no fuzzy clones)
            is_family = False
            if deg in (2, 3) and not same_person and fuzzy_in_ent == 0:
                dob_diffs = [abs(int(dob_ord[a]) - int(dob_ord[b])) for a, b in combinations(members, 2)]
                if u_last == 1 and min(dob_diffs) >= 180 and min_gap_hrs >= 3.5:
                    if field == "device_id" and u_sim == deg:
                        is_family = True
                    elif field == "payout_account_hash" and u_dev == deg and u_sim == deg:
                        is_family = True
                    elif field == "sim_hash" and u_dev == deg and u_pay == deg:
                        is_family = True

            # 4. Benign recycled telecom SIM
            is_recycled_sim = (
                field == "sim_hash" and deg == 2 and u_dev == 2 and u_pay == 2
                and span_days >= 20.0 and u_last == 2
            )

            entity_info[(field, val)] = {
                "deg": deg, "span_days": span_days, "min_gap_hrs": min_gap_hrs,
                "max_48h": max_48h, "web_ratio": web_ratio, "fuzzy_in_ent": fuzzy_in_ent,
                "same_person": same_person, "is_kiosk": is_kiosk,
                "is_family": is_family, "is_recycled_sim": is_recycled_sim,
            }

    features = [
        {
            "shared_device_degree": 0, "shared_sim_degree": 0, "shared_payout_degree": 0,
            "clean_dev_deg": 0, "clean_sim_deg": 0, "clean_pay_deg": 0,
            "fuzzy_deg": 0, "kiosk_flag": 0, "repeat_flag": 0, "family_flag": 0,
            "nbrs_48h": 0, "nbrs_7d": 0, "nbrs_30d": 0,
            "min_gap_hrs": 9999.0, "weighted_degree": 0.0,
            "relation_count": 0, "multi_rel_edges": 0, "peer_count": 0,
            "fraudar_score": 0.0,
        }
        for _ in range(n)
    ]

    pair_rels = defaultdict(set)
    pair_w = defaultdict(float)

    for field, groups in ent_groups.items():
        fkey = {
            "device_id": "shared_device_degree",
            "sim_hash": "shared_sim_degree",
            "payout_account_hash": "shared_payout_degree",
        }[field]
        cfkey = {
            "device_id": "clean_dev_deg",
            "sim_hash": "clean_sim_deg",
            "payout_account_hash": "clean_pay_deg",
        }[field]

        for val, members in groups.items():
            deg = len(members)
            if deg < 2:
                continue
            info = entity_info[(field, val)]
            for i in members:
                features[i][fkey] = max(features[i][fkey], deg - 1)
                if info["is_kiosk"]:
                    features[i]["kiosk_flag"] = 1
                if info["same_person"]:
                    features[i]["repeat_flag"] = 1
                if info["is_family"]:
                    features[i]["family_flag"] = 1

            # Suppress benign kiosks, repeat borrowers, and recycled SIMs from ring propagation
            if info["is_kiosk"] or info["same_person"] or info["is_recycled_sim"]:
                continue

            # FRAUDAR column-weighted edge score: alpha / log(deg + c)
            w = REL_ALPHA[field] / math.log(deg + FRAUDAR_C)
            if info["is_family"]:
                w *= 0.20

            for i in members:
                if not info["is_family"]:
                    features[i][cfkey] = max(features[i][cfkey], deg - 1)

            if deg <= 40:
                pairs = combinations(members, 2)
            else:
                ms = sorted(members, key=lambda idx: ts_sec[idx])
                pairs = [(ms[k], ms[k + 1]) for k in range(deg - 1)] + [(ms[0], ms[k]) for k in range(2, deg)]

            for i, j in pairs:
                key = (i, j) if i < j else (j, i)
                pair_rels[key].add(field)
                pair_w[key] += w

    # Tier-2 Fellegi-Sunter Probabilistic Entity Resolution (within same PIN + DOB <= 35 days)
    by_pin = defaultdict(list)
    for i, p in enumerate(pins):
        by_pin[p].append(i)

    same_pin_links = []
    for pin, idxs in by_pin.items():
        if len(idxs) < 2:
            continue
        idxs_sorted = sorted(idxs, key=lambda idx: dob_ord[idx])
        m = len(idxs_sorted)
        for a in range(m):
            i = idxs_sorted[a]
            di = int(dob_ord[i])
            fi, li = firsts[i], lasts[i]
            for b in range(a + 1, m):
                j = idxs_sorted[b]
                if int(dob_ord[j]) - di > 35:
                    break
                if rows[i]["payout_account_hash"] == rows[j]["payout_account_hash"] and abs(ts_sec[i] - ts_sec[j]) >= 72 * 3600:
                    continue
                prob, _ = fellegi_sunter_identity_score(
                    fi, li, di, pin, firsts[j], lasts[j], int(dob_ord[j]), pin, last_tf, pin_tf
                )
                if prob >= 0.72:
                    key = (i, j) if i < j else (j, i)
                    dt_days = abs(ts_sec[i] - ts_sec[j]) / 86400.0
                    fw = (1.5 if dt_days <= 5.0 else (1.1 if dt_days <= 20.0 else 0.85)) * prob
                    pair_rels[key].add("fuzzy_identity")
                    pair_w[key] += fw
                    features[i]["fuzzy_deg"] += 1
                    features[j]["fuzzy_deg"] += 1
                    same_pin_links.append(key)

    payouts = [str(r["payout_account_hash"]) for r in rows]
    for i, j in find_cross_pin_clones(firsts, lasts, dob_ord, pins, payouts, ts_sec, same_pin_links):
        pair_rels[(i, j)].add("fuzzy_identity")
        pair_w[(i, j)] += 1.0
        features[i]["fuzzy_deg"] += 1
        features[j]["fuzzy_deg"] += 1

    branch_burst_nodes = set()
    for burst in find_branch_bursts([str(r["ifsc"]).strip() for r in rows], ts_sec):
        # A burst of one account's own applications is already covered by the payout link.
        if len({payouts[i] for i in burst}) < BRANCH_MIN_APPS:
            continue
        branch_burst_nodes.update(burst)
        for a, b in zip(burst, burst[1:]):
            key = (min(a, b), max(a, b))
            pair_rels[key].add("branch_burst")
            pair_w[key] += 1.0

    # Add weighted temporal edges & populate Module 2 temporal neighborhood features
    node_rel_sets = [set() for _ in range(n)]
    for (i, j), rels in pair_rels.items():
        rc = len(rels)
        dt_hrs = abs(ts_sec[i] - ts_sec[j]) / 3600.0
        t_boost = 1.25 if dt_hrs <= 48.0 else (1.05 if dt_hrs <= 168.0 else 0.90)
        w = (pair_w[(i, j)] + 0.55 * max(0, rc - 1)) * t_boost
        graph.add_edge(i, j, weight=w, relations=rc, rel_types=rels, dt_hrs=dt_hrs)

        for u in (i, j):
            features[u]["weighted_degree"] += w
            features[u]["peer_count"] += 1
            node_rel_sets[u].update(rels)
            if rc >= 2:
                features[u]["multi_rel_edges"] += 1
            if dt_hrs < features[u]["min_gap_hrs"]:
                features[u]["min_gap_hrs"] = dt_hrs
            if dt_hrs <= 48.0:
                features[u]["nbrs_48h"] += 1
            if dt_hrs <= 168.0:
                features[u]["nbrs_7d"] += 1
            if dt_hrs <= 720.0:
                features[u]["nbrs_30d"] += 1

    for i in range(n):
        features[i]["relation_count"] = len(node_rel_sets[i])
        features[i]["max_entity_degree"] = max(
            features[i]["shared_device_degree"],
            features[i]["shared_sim_degree"],
            features[i]["shared_payout_degree"],
        )

    aux = {
        "ts_sec": ts_sec, "dob_ord": dob_ord, "lasts": lasts,
        "pins": pins, "channels": channels, "entity_info": entity_info, "ent_groups": ent_groups,
        "branch_burst_nodes": branch_burst_nodes,
    }
    return graph, features, aux


def build_graph(rows):
    """Public 2-tuple contract (graph, features) preserved for unit tests and external callers."""
    graph, features, _ = build_graph_with_context(rows)
    return graph, features
