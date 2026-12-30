"""Ring-membership refinement applied after the V5 detector has scored every application.

This stage decides only which applications carry a ring_id. It never changes fraud_score, so
application-level detection is exactly what it was before. Uses applications.csv columns only.

Each rule is a switch on RingPolicy so that it can be measured on its own
(scripts/ablate_ring_rules.py). Rules that are off by default did not earn their place in that test.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import datetime as dt
from itertools import combinations

import networkx as nx

from .entity_resolution import names_fuzzy_match, norm_name_tokens

ENTITY_FIELDS = ("device_id", "sim_hash", "payout_account_hash")


@dataclass(frozen=True)
class RingPolicy:
    # Rule 1: an assisted-service (kiosk) session is not a ring.
    service_session_filter: bool = True
    service_max_size: int = 8
    service_max_span_hrs: float = 8.0
    service_first_hour: int = 8
    service_last_hour: int = 19
    # The same terminal used on many separate days (same limits as the graph builder's kiosk profile).
    terminal_min_span_days: float = 12.0
    terminal_max_in_48h: int = 3
    terminal_max_size: int = 40

    # Rule 1b: a phone number reissued to strangers over months is not a ring.
    reissued_sim_filter: bool = True
    reissue_max_size: int = 4
    reissue_min_gap_days: float = 20.0  # same gap the graph builder uses for two users of one SIM

    # Rule 1c: relatives sharing one phone are not a ring, even when they apply on the same evening.
    family_phone_filter: bool = True
    family_max_size: int = 6
    family_min_dob_gap_days: int = 366  # look-alike names closer than this are treated as one identity

    # Rule 2: small groups that look like pieces of one operation are reported as one ring.
    stitch_sibling_pods: bool = True
    pod_max_size: int = 6
    pod_max_gap_hrs: float = 72.0

    # Rule 3: cut links that rest only on fuzzy identity and are the sole bridge between two groups.
    split_weak_bridges: bool = False

    # Rule 4: a group with no shared identifier needs more than one matching pair, close in time.
    fuzzy_needs_corroboration: bool = False
    fuzzy_max_span_hrs: float = 72.0

    # Rule 5: require this many independent evidence signals (0 = off).
    min_evidence_signals: int = 0


DEFAULT_POLICY = RingPolicy()


def _ts(row) -> dt.datetime:
    return dt.datetime.fromisoformat(str(row["ts"]).replace("Z", "+00:00")).replace(tzinfo=None)


def _span_hrs(members, times) -> float:
    return (max(times[i] for i in members) - min(times[i] for i in members)).total_seconds() / 3600.0


def _has_identity_clone(members, rows) -> bool:
    for a, b in combinations(members, 2):
        fa, la = norm_name_tokens(rows[a]["name"])
        fb, lb = norm_name_tokens(rows[b]["name"])
        if names_fuzzy_match(fa, la, fb, lb) >= 0.80:
            return True
    return False


def is_service_session(members, rows, times, policy: RingPolicy) -> bool:
    """One web terminal, one locality, a different person with own SIM and account each time, either in one
    daytime session or spread over many days.

    Trade-off: a fraud farm that looks exactly like this is left out of the ring list. Its members
    keep their fraud_score.
    """
    size = len(members)
    if size < 3 or size > policy.terminal_max_size:
        return False
    group = [rows[i] for i in members]
    if len({r["device_id"] for r in group}) != 1:
        return False
    if len({r["sim_hash"] for r in group}) != size or len({r["payout_account_hash"] for r in group}) != size:
        return False
    if len({str(r["pin_code"]).strip() for r in group}) != 1:
        return False
    if any(str(r["channel"]).strip().lower() != "web" for r in group):
        return False
    span = _span_hrs(members, times)
    if span >= policy.terminal_min_span_days * 24:
        ordered = sorted(times[i] for i in members)
        k = policy.terminal_max_in_48h
        busy = any((ordered[j + k] - ordered[j]).total_seconds() <= 48 * 3600 for j in range(size - k))
        return not busy and not _has_identity_clone(members, rows)
    if size > policy.service_max_size or span > policy.service_max_span_hrs:
        return False
    if any(not policy.service_first_hour <= times[i].hour <= policy.service_last_hour for i in members):
        return False
    return not _has_identity_clone(members, rows)


def is_reissued_sim(members, rows, times, policy: RingPolicy) -> bool:
    """One SIM, a different surname, device and account each time, and weeks between every two uses.

    Trade-off: a fraud ring that reuses only a SIM this slowly is left out of the ring list.
    """
    size = len(members)
    if size < 3 or size > policy.reissue_max_size:
        return False
    group = [rows[i] for i in members]
    if len({r["sim_hash"] for r in group}) != 1:
        return False
    if len({r["device_id"] for r in group}) != size or len({r["payout_account_hash"] for r in group}) != size:
        return False
    if len({norm_name_tokens(r["name"])[1] for r in group}) != size:
        return False
    ordered = sorted(times[i] for i in members)
    min_gap = policy.reissue_min_gap_days * 86400
    return all((b - a).total_seconds() >= min_gap for a, b in zip(ordered, ordered[1:]))


def is_family_phone(members, rows, policy: RingPolicy) -> bool:
    """One phone, one surname, one PIN, and clearly different people with their own SIM and account.

    Farms that re-use an identity fail the date-of-birth test; farms of strangers fail the surname test.
    """
    size = len(members)
    if size < 3 or size > policy.family_max_size:
        return False
    group = [rows[i] for i in members]
    if len({r["device_id"] for r in group}) != 1 or len({str(r["pin_code"]).strip() for r in group}) != 1:
        return False
    if len({r["sim_hash"] for r in group}) != size or len({r["payout_account_hash"] for r in group}) != size:
        return False
    names = [norm_name_tokens(r["name"]) for r in group]
    if len({last for _, last in names}) != 1:
        return False
    births = [dt.date.fromisoformat(str(r["dob"])) for r in group]
    return not any(
        abs((births[a] - births[b]).days) < policy.family_min_dob_gap_days
        and names_fuzzy_match(*names[a], *names[b]) >= 0.80
        for a, b in combinations(range(size), 2)
    )


def _shared_fields(members, rows) -> frozenset:
    return frozenset(f for f in ENTITY_FIELDS if len({rows[i][f] for i in members}) < len(members))


def stitch_sibling_pods(groups, rows, times, policy: RingPolicy):
    """Union small groups that share the same kind of identifier, overlap in time and share a PIN or IFSC.

    Only groups already accepted as rings are considered, so this can lower the ring count but can
    never pull a new application into a ring.
    """
    info = []
    for members in groups:
        fields = _shared_fields(members, rows)
        eligible = len(members) <= policy.pod_max_size and len(fields) == 1
        info.append((
            eligible, fields,
            {str(rows[i]["pin_code"]) for i in members}, {str(rows[i]["ifsc"]) for i in members},
            min(times[i] for i in members), max(times[i] for i in members),
        ))
    link = nx.Graph()
    link.add_nodes_from(range(len(groups)))
    for a, b in combinations(range(len(groups)), 2):
        ok_a, f_a, pin_a, ifsc_a, lo_a, hi_a = info[a]
        ok_b, f_b, pin_b, ifsc_b, lo_b, hi_b = info[b]
        if not (ok_a and ok_b and f_a == f_b):
            continue
        gap = max(0.0, (max(lo_a, lo_b) - min(hi_a, hi_b)).total_seconds() / 3600.0)
        if gap <= policy.pod_max_gap_hrs and (pin_a & pin_b or ifsc_a & ifsc_b):
            link.add_edge(a, b)
    return [sorted(i for k in comp for i in groups[k]) for comp in nx.connected_components(link)]


def split_weak_bridges(members, graph):
    """Remove fuzzy-identity-only bridge edges when both sides are still groups of 3 or more."""
    sub = nx.Graph(graph.subgraph(members))
    for u, v in list(nx.bridges(sub)):
        if sub[u][v].get("rel_types") != {"fuzzy_identity"}:
            continue
        data = sub[u][v]
        sub.remove_edge(u, v)
        if min(len(nx.node_connected_component(sub, u)), len(nx.node_connected_component(sub, v))) < 3:
            sub.add_edge(u, v, **data)
    return [sorted(c) for c in nx.connected_components(sub)]


def evidence_signals(members, rows, times, graph) -> list:
    """Independent, human-readable reasons to believe the group is coordinated."""
    signals = []
    for field in ENTITY_FIELDS:
        if max(Counter(rows[i][field] for i in members).values()) >= 3:
            signals.append(f"{field} reused by 3+ applications")
    relations = set()
    for _, _, data in graph.subgraph(members).edges(data=True):
        relations |= data.get("rel_types", set())
    if len(relations) >= 2:
        signals.append("two or more relationship types")
    if "fuzzy_identity" in relations:
        signals.append("near-duplicate identities")
    ordered = sorted(times[i] for i in members)
    if any((ordered[k + 2] - ordered[k]).total_seconds() <= 48 * 3600 for k in range(len(ordered) - 2)):
        signals.append("3+ applications within 48 hours")
    if len(members) >= 5:
        signals.append("5+ applications")
    return signals


def refine_rings(rows, graph, ring_explanations, policy: RingPolicy = DEFAULT_POLICY):
    """Return (ring_ids, ring_explanations) after applying the policy to the V5 ring list."""
    times = [_ts(r) for r in rows]
    groups = [list(e["member_indices"]) for e in ring_explanations]

    if policy.split_weak_bridges:
        groups = [part for g in groups for part in split_weak_bridges(g, graph) if len(part) >= 3]
    if policy.service_session_filter:
        groups = [g for g in groups if not is_service_session(g, rows, times, policy)]
    if policy.reissued_sim_filter:
        groups = [g for g in groups if not is_reissued_sim(g, rows, times, policy)]
    if policy.family_phone_filter:
        groups = [g for g in groups if not is_family_phone(g, rows, policy)]
    if policy.fuzzy_needs_corroboration:
        groups = [
            g for g in groups
            if _shared_fields(g, rows)
            or (graph.subgraph(g).number_of_edges() >= 2 and _span_hrs(g, times) <= policy.fuzzy_max_span_hrs)
        ]
    if policy.min_evidence_signals:
        groups = [g for g in groups if len(evidence_signals(g, rows, times, graph)) >= policy.min_evidence_signals]
    if policy.stitch_sibling_pods:
        groups = stitch_sibling_pods(groups, rows, times, policy)

    by_members = {tuple(e["member_indices"]): e for e in ring_explanations}
    ring_ids = [""] * len(rows)
    refined = []
    for number, members in enumerate(sorted(groups, key=lambda g: min(g)), 1):
        ring_id = f"R{number:04d}"
        for i in members:
            ring_ids[i] = ring_id
        original = by_members.get(tuple(members))
        if original is None:
            parts = [e for e in ring_explanations if set(e["member_indices"]) & set(members)]
            reasons = list(dict.fromkeys(r for e in parts for r in e["reasons"]))
            note = (f"Linked groups: {len(parts)} small groups with the same kind of shared identifier, "
                    "active within days of each other in the same PIN or bank branch.")
            original = {
                "risk_score": max(e["risk_score"] for e in parts),
                "exposure_inr": int(sum(int(float(rows[i]["amount"])) for i in members)),
                "span_days": round(_span_hrs(members, times) / 24.0, 2),
                "reasons": ([note] if len(parts) > 1 else []) + reasons[:2],
            }
        refined.append({**original, "ring_id": ring_id, "size": len(members), "member_indices": members})
    return ring_ids, refined
