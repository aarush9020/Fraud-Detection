#!/usr/bin/env python3
"""Measure each ring rule on its own and combined, on the development datasets (offline only)."""
from __future__ import annotations

import sys
import tempfile
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_detectors import datasets, measure  # noqa: E402
from src.detector import score_applications  # noqa: E402
from src.ring_refiner import RingPolicy  # noqa: E402

OFF = dict(service_session_filter=False, stitch_sibling_pods=False, reissued_sim_filter=False,
           family_phone_filter=False)
VARIANTS = {
    "baseline (all rules off)": RingPolicy(**OFF),
    "+ service-session filter": RingPolicy(**{**OFF, "service_session_filter": True}),
    "+ sibling-pod stitching": RingPolicy(**{**OFF, "stitch_sibling_pods": True}),
    "+ weak-bridge splitting": RingPolicy(**{**OFF, "split_weak_bridges": True}),
    "+ fuzzy corroboration": RingPolicy(**{**OFF, "fuzzy_needs_corroboration": True}),
    "+ 2 evidence signals": RingPolicy(**{**OFF, "min_evidence_signals": 2}),
    "+ 3 evidence signals": RingPolicy(**{**OFF, "min_evidence_signals": 3}),
    "default policy": RingPolicy(),
    "default + 2 signals": RingPolicy(min_evidence_signals=2),
}
COLS = ("ring_precision", "ring_recall", "predicted_rings", "honest_groups", "fragment_groups", "score")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        data = list(datasets("dev", Path(tmp)))
    print(f"{'variant':28s}" + "".join(f"{c:>17s}" for c in COLS) + "   worst ring-recall drop")
    base_recall = None
    for name, policy in VARIANTS.items():
        results = [measure(rows, truth, partial(score_applications, policy=policy))[0]
                   for _, _, rows, truth in data]
        recall = [r["ring_recall"] for r in results]
        base_recall = base_recall or recall
        print(f"{name:28s}" + "".join(f"{sum(r[c] for r in results) / len(results):17.3f}" for c in COLS)
              + f"   {max(b - a for a, b in zip(recall, base_recall)):.3f}")


if __name__ == "__main__":
    main()
