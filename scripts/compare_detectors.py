#!/usr/bin/env python3
"""Compare the frozen V5 baseline with the current detector on identical inputs (offline only).

Labels are read here for scoring and are never passed to either detector.

  python scripts/compare_detectors.py --set dev       # data that may be looked at while designing
  python scripts/compare_detectors.py --set holdout   # fresh seeds, to be run after the rules are frozen
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import ring_metrics, roc_recall_at_fpr  # noqa: E402
from scripts.blind_generator import generate as generate_blind  # noqa: E402
from src.alt_generator import generate_alt_dataset  # noqa: E402
from src.config import GeneratorConfig  # noqa: E402
from src.detector import score_applications as improved  # noqa: E402
from src.detector_v5_baseline import score_applications as baseline  # noqa: E402
from src.pipeline import generate_dataset  # noqa: E402

SETS = {
    "dev": {"main": (101, 202, 303, 404), "blind": (9001, 9002, 9003), "alt": (777,), "fixed": True},
    "holdout": {"main": tuple(range(1001, 1011)), "blind": tuple(range(7001, 7006)),
                "alt": (888, 999), "fixed": False},
    "final": {"main": tuple(range(5001, 5009)), "blind": tuple(range(6001, 6005)), "alt": (2222, 3333), "fixed": False},
}


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def truth_of(labels):
    return {r["application_id"]: r["ring_id"] for r in labels}


def specs(which):
    spec = SETS[which]
    names = ["main-42", "organiser-sample", "notebook"] if spec["fixed"] else []
    return names + [f"{family}-{seed}" for family in ("main", "blind", "alt") for seed in spec[family]]


def load(name, tmp: Path):
    """Return (generator family, rows, truth) for one dataset name."""
    fixed = {"main-42": None, "organiser-sample": "testcases_sample",
             "notebook": "testcases_external/notebook_generator"}
    if name in fixed:
        if name == "main-42":
            generate_dataset(GeneratorConfig(seed=42), output_dir=tmp / "m42", write_report=False)
            folder = tmp / "m42/testcases"
        else:
            folder = ROOT / fixed[name]
        return "fixed", read(folder / "applications.csv"), truth_of(read(folder / "labels.csv"))
    family, seed = name.split("-")
    seed = int(seed)
    if family == "main":
        paths, _, _ = generate_dataset(GeneratorConfig(seed=seed), output_dir=tmp / name, write_report=False)
        return family, read(paths["applications_csv"]), truth_of(read(paths["labels_csv"]))
    if family == "blind":
        generate_blind(seed, tmp / name)
        return family, read(tmp / name / "applications.csv"), truth_of(read(tmp / name / "labels.csv"))
    apps, labels, _ = generate_alt_dataset(seed=seed, n_apps=2500)
    rows = [{k: str(v) for k, v in r.items()} for r in apps.to_dict("records")]
    return family, rows, truth_of(labels.to_dict("records"))


def datasets(which, tmp: Path):
    for name in specs(which):
        family, rows, truth = load(name, tmp)
        yield name, family, rows, truth


def ring_analysis(truth, predicted):
    """Classify predicted groups and ground-truth rings (Jaccard >= 0.5, greedy one-to-one)."""
    t_sets, p_sets = defaultdict(set), defaultdict(set)
    for app, ring in truth.items():
        t_sets[ring].add(app)
    for app, ring in predicted.items():
        if ring:
            p_sets[ring].add(app)
    cands = sorted(((len(t & p) / len(t | p), tid, pid) for tid, t in t_sets.items()
                    for pid, p in p_sets.items() if t & p), reverse=True)
    t_match, p_match = {}, {}
    for j, tid, pid in cands:
        if j >= 0.5 and tid not in t_match and pid not in p_match:
            t_match[tid], p_match[pid] = (pid, j), (tid, j)

    false_groups = []
    for pid, members in p_sets.items():
        if pid not in p_match:
            fraud = sum(1 for a in members if a in truth)
            kind = "fragment" if fraud * 2 > len(members) else "honest"
            false_groups.append({"id": pid, "size": len(members), "fraud_members": fraud, "kind": kind,
                                 "from": sorted({truth[a] for a in members if a in truth})})
    rings = {}
    for tid, members in sorted(t_sets.items()):
        parts = {pid: len(members & p) for pid, p in p_sets.items() if members & p}
        rings[tid] = {
            "size": len(members), "matched": t_match.get(tid, (None, 0.0))[0],
            "jaccard": round(t_match.get(tid, (None, 0.0))[1], 2),
            "status": "matched" if tid in t_match else ("fragmented" if len(parts) > 1 else "missed"),
            "pieces": parts,
        }
    merged = [pid for pid, p in p_sets.items()
              if sum(1 for t in t_sets.values() if len(t & p) * 2 >= len(t)) >= 2]
    return {"rings": rings, "false_groups": false_groups, "merged": merged}


def measure(rows, truth, detector):
    scores, ring_ids = detector(rows)
    ids = [r["application_id"] for r in rows]
    predicted = dict(zip(ids, ring_ids))
    y = [a in truth for a in ids]
    recall2 = roc_recall_at_fpr(y, scores, 0.02)
    precision, ring_recall, n_pred, n_true, n_match = ring_metrics(truth, predicted)
    info = ring_analysis(truth, predicted)
    flagged = [bool(r) for r in ring_ids]
    return {
        "recall_at_2fpr": recall2, "ring_precision": precision, "ring_recall": ring_recall,
        "true_rings": n_true, "predicted_rings": n_pred, "matched_rings": n_match,
        "score": 50 * recall2 + 25 * precision + 25 * ring_recall,
        "honest_groups": sum(g["kind"] == "honest" for g in info["false_groups"]),
        "fragment_groups": sum(g["kind"] == "fragment" for g in info["false_groups"]),
        "merged_groups": len(info["merged"]),
        "missed_rings": sum(r["status"] == "missed" for r in info["rings"].values()),
        "fragmented_rings": sum(r["status"] == "fragmented" for r in info["rings"].values()),
        "honest_apps_in_rings": sum(f and not t for f, t in zip(flagged, y)),
        "fraud_apps_outside_rings": sum(t and not f for f, t in zip(flagged, y)),
    }, info, scores


def compare_one(name):
    with tempfile.TemporaryDirectory() as tmp:
        family, rows, truth = load(name, Path(tmp))
    entry = {"generator": family}
    for label, det in (("old", baseline), ("new", improved)):
        metrics, info, _ = measure(rows, truth, det)
        entry[label] = {**metrics, "detail": info}
    return name, entry


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", choices=sorted(SETS), default="dev")
    ap.add_argument("--json", help="Optional path for the full report")
    ap.add_argument("--detail", action="store_true", help="Print ring-level detail")
    args = ap.parse_args()
    report = {}
    cols = ("recall_at_2fpr", "ring_precision", "ring_recall", "predicted_rings", "matched_rings",
            "true_rings", "honest_groups", "fragment_groups", "score")
    print(f"{'dataset':18s} {'ver':4s} " + " ".join(f"{c[:11]:>11s}" for c in cols))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, entry in pool.map(compare_one, specs(args.set)):
            report[name] = entry
            for label in ("old", "new"):
                metrics, info = entry[label], entry[label]["detail"]
                print(f"{name:18s} {label:4s} " + " ".join(
                    f"{metrics[c]:11.3f}" if isinstance(metrics[c], float) else f"{metrics[c]:11d}" for c in cols))
                if args.detail:
                    print("    false groups:", info["false_groups"])
                    print("    not matched:", {k: v for k, v in info["rings"].items() if v["status"] != "matched"})
    print("\nMeans by generator")
    for family in sorted({e["generator"] for e in report.values()}):
        group = [e for e in report.values() if e["generator"] == family]
        for label in ("old", "new"):
            print(f"{family:18s} {label:4s} " + " ".join(
                f"{sum(e[label][c] for e in group) / len(group):11.3f}" for c in cols))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
