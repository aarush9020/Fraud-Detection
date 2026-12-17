"""Central Entity Manager and internal multi-relational graph tracker."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np


@dataclass
class EntityRecord:
    """Metadata tracked internally for a synthetic entity (never exported to applications.csv)."""

    entity_id: str
    entity_type: str  # device | sim | payout | upi
    origin: str       # legit | legit_family | legit_household | legit_kiosk | legit_repeat | fraud_ring
    owner_ring_id: Optional[str] = None
    linked_ifsc: Optional[str] = None
    linked_pin: Optional[str] = None
    app_refs: List[str] = field(default_factory=list)  # internal temp keys before shuffling


class EntityManager:
    """Deterministic registry guaranteeing stable IDs whenever an entity is reused."""

    def __init__(self, rng: np.random.Generator, hash_salt: str = "bfb-ps02-v1") -> None:
        self._rng = rng
        self._salt = hash_salt
        self._counters: Dict[str, int] = {"device": 0, "sim": 0, "payout": 0, "upi": 0}
        self._entities: Dict[str, EntityRecord] = {}
        self._by_type: Dict[str, List[str]] = {"device": [], "sim": [], "payout": [], "upi": []}
        self._app_entity_links: List[Tuple[str, str, str]] = []  # (temp_key, entity_type, entity_id)

    def _mint_hash(self, entity_type: str, idx: int) -> str:
        nonce = int(self._rng.integers(0, 1 << 62))
        payload = f"{self._salt}:{entity_type}:{idx}:{nonce}".encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:16]
        if entity_type == "device":
            return f"d_{digest}"
        return digest

    def create_entity(
        self,
        entity_type: str,
        origin: str = "legit",
        owner_ring_id: Optional[str] = None,
        linked_ifsc: Optional[str] = None,
        linked_pin: Optional[str] = None,
        custom_id: Optional[str] = None,
    ) -> str:
        if entity_type not in self._counters:
            raise ValueError(f"Unsupported entity_type: {entity_type}")
        idx = self._counters[entity_type]
        self._counters[entity_type] += 1
        eid = custom_id if custom_id is not None else self._mint_hash(entity_type, idx)
        while eid in self._entities:
            idx += 1
            eid = self._mint_hash(entity_type, idx)
        self._entities[eid] = EntityRecord(
            entity_id=eid,
            entity_type=entity_type,
            origin=origin,
            owner_ring_id=owner_ring_id,
            linked_ifsc=linked_ifsc,
            linked_pin=linked_pin,
        )
        self._by_type[entity_type].append(eid)
        return eid

    def get(self, entity_id: str) -> EntityRecord:
        return self._entities[entity_id]

    def list_entities(
        self,
        entity_type: str,
        origins: Optional[Set[str]] = None,
    ) -> List[str]:
        ids = self._by_type[entity_type]
        if origins is None:
            return list(ids)
        return [eid for eid in ids if self._entities[eid].origin in origins]

    def register_usage(self, temp_app_key: str, entity_type: str, entity_id: str) -> None:
        rec = self._entities[entity_id]
        rec.app_refs.append(temp_app_key)
        self._app_entity_links.append((temp_app_key, entity_type, entity_id))

    @property
    def entity_count(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self._by_type.items()}

    def all_records(self) -> Dict[str, EntityRecord]:
        return self._entities


class MultiRelationalGraph:
    """Internal bipartite (application <-> entity) and projected multi-relational graph."""

    def __init__(self) -> None:
        self.bipartite = nx.Graph()
        self.app_projection = nx.MultiGraph()
        self.app_nodes: Set[str] = set()
        self.entity_nodes: Dict[str, Set[str]] = {"device": set(), "sim": set(), "payout": set()}

    @classmethod
    def from_dataframe(cls, apps_df, labels_df=None) -> "MultiRelationalGraph":
        g = cls()
        ring_map = {}
        if labels_df is not None and len(labels_df) > 0:
            ring_map = dict(zip(labels_df["application_id"], labels_df["ring_id"]))

        entity_to_apps: Dict[Tuple[str, str], List[str]] = {}
        for row in apps_df.itertuples(index=False):
            aid = row.application_id
            g.app_nodes.add(aid)
            is_fraud = 1 if aid in ring_map else 0
            g.bipartite.add_node(
                aid,
                node_type="application",
                ts=row.ts,
                is_fraud=is_fraud,
                ring_id=ring_map.get(aid, ""),
            )
            g.app_projection.add_node(
                aid,
                is_fraud=is_fraud,
                ring_id=ring_map.get(aid, ""),
            )
            for rel, eid in (
                ("device", row.device_id),
                ("sim", row.sim_hash),
                ("payout", row.payout_account_hash),
            ):
                enode = f"{rel}:{eid}"
                g.entity_nodes[rel].add(enode)
                if not g.bipartite.has_node(enode):
                    g.bipartite.add_node(enode, node_type=rel, raw_id=eid)
                g.bipartite.add_edge(aid, enode, relation=rel)
                entity_to_apps.setdefault((rel, enode), []).append(aid)

        # Build application-to-application multi-relational projection
        for (rel, enode), members in entity_to_apps.items():
            if len(members) < 2:
                continue
            # Cap pairwise clique edges only for summary projection if node degree extreme
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    g.app_projection.add_edge(
                        members[i], members[j], relation=rel, via=enode
                    )
        return g

    def degree_stats_by_type(self) -> Dict[str, dict]:
        stats = {}
        for rel, enodes in self.entity_nodes.items():
            degs = [self.bipartite.degree(n) for n in enodes]
            arr = np.array(degs, dtype=int) if degs else np.array([0])
            shared = int(np.sum(arr > 1))
            stats[rel] = {
                "unique_entities": len(enodes),
                "shared_entities": shared,
                "shared_pct": round(100.0 * shared / max(1, len(enodes)), 2),
                "min_deg": int(arr.min()),
                "median_deg": float(np.median(arr)),
                "mean_deg": round(float(arr.mean()), 4),
                "p95_deg": float(np.percentile(arr, 95)),
                "max_deg": int(arr.max()),
                "deg_histogram": {
                    int(k): int(v) for k, v in zip(*np.unique(arr, return_counts=True))
                },
            }
        return stats

    def component_stats(self) -> dict:
        comps = [
            [n for n in c if n in self.app_nodes]
            for c in nx.connected_components(self.bipartite)
        ]
        sizes = sorted([len(c) for c in comps if c], reverse=True)
        arr = np.array(sizes, dtype=int)
        multi = [s for s in sizes if s > 1]
        return {
            "total_components": len(sizes),
            "singleton_components": int(np.sum(arr == 1)),
            "multi_app_components": len(multi),
            "apps_in_multi_components": int(sum(multi)),
            "largest_10_component_sizes": sizes[:10],
            "multi_component_size_mean": round(float(np.mean(multi)), 2) if multi else 0.0,
            "multi_component_size_median": float(np.median(multi)) if multi else 0.0,
        }

    def entity_purity_stats(self) -> Dict[str, dict]:
        """Measure mixed (legit+fraud), fraud-only, and legit-only shared entities."""
        out = {}
        for rel, enodes in self.entity_nodes.items():
            legit_only_shared = 0
            fraud_only_shared = 0
            mixed_shared = 0
            legit_apps_on_shared = 0
            fraud_apps_on_shared = 0
            for enode in enodes:
                nbrs = list(self.bipartite.neighbors(enode))
                if len(nbrs) < 2:
                    continue
                nf = sum(self.bipartite.nodes[a]["is_fraud"] for a in nbrs)
                nl = len(nbrs) - nf
                legit_apps_on_shared += nl
                fraud_apps_on_shared += nf
                if nf == 0:
                    legit_only_shared += 1
                elif nl == 0:
                    fraud_only_shared += 1
                else:
                    mixed_shared += 1
            out[rel] = {
                "legit_only_shared_entities": legit_only_shared,
                "fraud_only_shared_entities": fraud_only_shared,
                "mixed_shared_entities": mixed_shared,
                "legit_apps_on_shared_entity": legit_apps_on_shared,
                "fraud_apps_on_shared_entity": fraud_apps_on_shared,
            }
        return out

    def ring_subgraph_metrics(self, ring_id: str) -> dict:
        """Verify structural connectivity and shared entities inside each labeled ring."""
        members = [
            n
            for n in self.app_nodes
            if self.bipartite.nodes[n]["ring_id"] == ring_id
        ]
        member_set = set(members)
        rel_entities = {"device": set(), "sim": set(), "payout": set()}
        internal_shared = {"device": 0, "sim": 0, "payout": 0}
        for m in members:
            for enode in self.bipartite.neighbors(m):
                rel = self.bipartite.nodes[enode]["node_type"]
                rel_entities[rel].add(enode)
        for rel, es in rel_entities.items():
            for enode in es:
                in_ring_deg = sum(1 for a in self.bipartite.neighbors(enode) if a in member_set)
                if in_ring_deg >= 2:
                    internal_shared[rel] += 1

        sub_proj = self.app_projection.subgraph(members)
        sub_simple = nx.Graph(sub_proj)
        comps = sorted([len(c) for c in nx.connected_components(sub_simple)], reverse=True)
        cross_ring_edges = 0
        for m in members:
            for nbr in set(self.app_projection.neighbors(m)):
                if nbr not in member_set:
                    cross_ring_edges += 1

        return {
            "members": len(members),
            "unique_devices": len(rel_entities["device"]),
            "unique_sims": len(rel_entities["sim"]),
            "unique_payouts": len(rel_entities["payout"]),
            "shared_devices_in_ring": internal_shared["device"],
            "shared_sims_in_ring": internal_shared["sim"],
            "shared_payouts_in_ring": internal_shared["payout"],
            "internal_edges_simple": sub_simple.number_of_edges(),
            "internal_edges_multi": sub_proj.number_of_edges(),
            "internal_components": comps,
            "largest_component_fraction": round(comps[0] / max(1, len(members)), 3),
            "external_overlap_edges_to_non_ring": cross_ring_edges,
        }
