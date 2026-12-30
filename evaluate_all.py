#!/usr/bin/env python3
"""PS-02 evaluation suite (offline only; never used by run.py).

Writes results/per_family_results.csv, cross_generator_matrix.csv, multi_seed_ci.csv and held_out_report.md.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from evaluate import ring_metrics, roc_recall_at_fpr
from scripts.compare_detectors import load, read, truth_of
from src.detector import IncrementalFraudScorer, extract_v4_features_and_rings
from src.detector_v4 import extract_v4_features_and_rings as extract_v4_previous
from src.detector_v5_baseline import extract_v4_features_and_rings as extract_v5_previous

BLIND_SEEDS = (6001, 6002, 6003, 6004)
OWN_SEEDS = tuple(range(5001, 5009))
CURRENT = "V6 (run.py)"
RELATION = {"testcases": "own", "main": "own", "alt": "own", "organiser": "organiser", "notebook": "diagnosis",
            "blind": "informed"}


def run_naive_baseline(rows):
    """Exact starter-kit baseline logic for comparison."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen = {}
    for i, r in enumerate(rows):
        for field in ("device_id", "sim_hash", "payout_account_hash"):
            key = (field, r[field])
            if key in first_seen:
                parent[find(i)] = find(first_seen[key])
            else:
                first_seen[key] = i
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    scores, rings = [], []
    for i in range(len(rows)):
        g = groups[find(i)]
        sz = len(g)
        scores.append(min(1.0, (sz - 1) / 10.0))
        rings.append(f"G{min(g):05d}" if sz >= 3 else "")
    return scores, rings


def score_official(apps_df, labels_df, scores, ring_ids):
    truth_ring = dict(zip(labels_df["application_id"], labels_df["ring_id"]))
    y_true = [aid in truth_ring for aid in apps_df["application_id"]]
    pred_ring = dict(zip(apps_df["application_id"], ring_ids))
    rec2 = float(roc_recall_at_fpr(y_true, scores, 0.02))
    rp, rr, n_pred, n_true, n_match = ring_metrics(truth_ring, pred_ring, threshold=0.5)
    total = 50.0 * rec2 + 25.0 * rp + 25.0 * rr
    return {
        "recall_at_2fpr": round(rec2, 4),
        "ring_precision": round(rp, 4),
        "ring_recall": round(rr, 4),
        "matched_rings": n_match,
        "predicted_rings": n_pred,
        "true_rings": n_true,
        "total_score": round(total, 2),
    }


DETECTORS = {
    "Starter-kit baseline": run_naive_baseline,
    "V4": lambda rows: extract_v4_previous(rows)[:2],
    "V5": lambda rows: extract_v5_previous(rows)[:2],
    CURRENT: lambda rows: extract_v4_features_and_rings(rows)[:2],
}


def evaluate_dataset(name):
    """Score every detector on one dataset. Labels are used for scoring only."""
    if name == "testcases":
        rows, truth = read("testcases/applications.csv"), truth_of(read("testcases/labels.csv"))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            _, rows, truth = load(name, Path(tmp))
    apps = pd.DataFrame(rows)
    labels = pd.DataFrame({"application_id": list(truth), "ring_id": list(truth.values())})
    return [{"dataset": name, "relation": RELATION[name.split("-")[0]], "detector": det,
             **score_official(apps, labels, *run(rows))} for det, run in DETECTORS.items()]


def main():
    res_dir = Path("results")
    res_dir.mkdir(exist_ok=True)

    # Load main testcases + audit metadata (for family mapping ONLY during offline evaluation)
    main_apps = pd.read_csv("testcases/applications.csv", dtype=str, keep_default_na=False)
    main_lbls = pd.read_csv("testcases/labels.csv", dtype=str, keep_default_na=False)
    meta = json.loads(Path("audit/ring_metadata.json").read_text(encoding="utf-8"))
    ring_to_fam = {r["ring_id"]: r["attack_family"] for r in meta["rings"]}

    # 1. Incremental per-application latency benchmark + Batch runtime
    rows_main = main_apps.to_dict("records")
    t0 = time.perf_counter()
    v4_sc, v4_rids, X_main, feat_names, _ = extract_v4_features_and_rings(rows_main)
    batch_s = round(time.perf_counter() - t0, 3)
    inc_stats = IncrementalFraudScorer().benchmark_stream(rows_main)
    is_fraud = main_apps["application_id"].isin(set(main_lbls["application_id"])).tolist()
    scorer, streamed = IncrementalFraudScorer(), {}
    for r in sorted(rows_main, key=lambda x: x["ts"]):
        streamed[r["application_id"]] = scorer.score_one(r)
    inc_recall = roc_recall_at_fpr(is_fraud, [streamed[a] for a in main_apps["application_id"]], 0.02)
    batch_recall = roc_recall_at_fpr(is_fraud, v4_sc, 0.02)

    # 2. Real 5-Fold Leave-One-Attack-Family-Out (LOAO) test
    # Compare Unsupervised V4 vs GADBench-style RandomForest & HGB trained strictly on the other 4 families
    families = sorted(set(ring_to_fam.values()))
    lbl_map = dict(zip(main_lbls["application_id"], main_lbls["ring_id"]))
    app_fams = np.array([ring_to_fam.get(lbl_map.get(aid, ""), "honest") for aid in main_apps["application_id"]])
    y_all = (app_fams != "honest").astype(int)

    loao_rows = []
    for held_fam in families:
        # Train tree ensemble ONLY on honest rows + the OTHER 4 attack families
        train_mask = app_fams != held_fam
        # Test strictly on honest rows + the HELD-OUT attack family
        test_mask = (app_fams == "honest") | (app_fams == held_fam)

        rf = RandomForestClassifier(n_estimators=120, max_depth=6, class_weight="balanced", random_state=42)
        hgb = HistGradientBoostingClassifier(max_depth=4, max_iter=100, class_weight="balanced", random_state=42)
        rf.fit(X_main[train_mask], y_all[train_mask])
        hgb.fit(X_main[train_mask], y_all[train_mask])

        y_te = y_all[test_mask].tolist()
        v4_te = np.array(v4_sc)[test_mask].tolist()
        rf_te = rf.predict_proba(X_main[test_mask])[:, 1].tolist()
        hgb_te = hgb.predict_proba(X_main[test_mask])[:, 1].tolist()
        hyb_te = (0.60 * np.array(v4_te) + 0.40 * np.array(rf_te)).tolist()

        # Ring recall specifically for rings belonging to held_fam
        fam_rids = {rid for rid, f in ring_to_fam.items() if f == held_fam}
        fam_lbls = main_lbls[main_lbls["ring_id"].isin(fam_rids)]
        truth_fam = dict(zip(fam_lbls["application_id"], fam_lbls["ring_id"]))
        pred_all = dict(zip(main_apps["application_id"], v4_rids))
        _, fam_rr, _, n_fam_rings, n_fam_matched = ring_metrics(truth_fam, pred_all, threshold=0.5)

        loao_rows.append({
            "held_out_family": held_fam,
            "n_members": int((app_fams == held_fam).sum()),
            "n_rings": int(n_fam_rings),
            "v6_rec_2fpr": round(float(roc_recall_at_fpr(y_te, v4_te, 0.02)), 4),
            "rf_rec_2fpr": round(float(roc_recall_at_fpr(y_te, rf_te, 0.02)), 4),
            "hgb_rec_2fpr": round(float(roc_recall_at_fpr(y_te, hgb_te, 0.02)), 4),
            "v6_rf_blend_rec_2fpr": round(float(roc_recall_at_fpr(y_te, hyb_te, 0.02)), 4),
            "v6_ring_recall": round(float(fam_rr), 4),
            "rings_matched": f"{n_fam_matched}/{n_fam_rings}",
        })

    loao_df = pd.DataFrame(loao_rows)
    loao_df.to_csv(res_dir / "per_family_results.csv", index=False)

    # 3. Cross-generator matrix. "relation" says how each dataset relates to the detector's design:
    #   own       - our generators
    #   organiser - the starter-kit sample
    #   diagnosis - its failures were used to design rules, so a good score here proves little
    #   informed  - fresh seeds, but of a generator that informed one rule (the web-kiosk filter)
    jobs = ["testcases", "main-42", "alt-777", "organiser-sample", "notebook"] + [f"blind-{s}" for s in BLIND_SEEDS]
    seeds = [f"main-{s}" for s in OWN_SEEDS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = dict(zip(jobs + seeds, pool.map(evaluate_dataset, jobs + seeds)))
    matrix_df = pd.DataFrame([row for name in jobs for row in results[name]])
    matrix_df.to_csv(res_dir / "cross_generator_matrix.csv", index=False)

    # 4. Multi-seed confidence intervals on our own (default) generator
    seed_df = pd.DataFrame([row for name in seeds for row in results[name] if row["detector"] == CURRENT])
    seed_df.to_csv(res_dir / "multi_seed_ci.csv", index=False)

    def mean_ci95(series):
        half = 1.96 * float(series.std(ddof=1)) / np.sqrt(len(series))
        return f"{series.mean():.3f} +/- {half:.3f}" if series.max() <= 1 else f"{series.mean():.1f} +/- {half:.1f}"

    def mean_score(detector, prefix):
        pick = matrix_df[(matrix_df["detector"] == detector) & matrix_df["dataset"].str.startswith(prefix)]
        return float(pick["total_score"].mean())

    own = {det: float(np.mean([r["total_score"] for n in seeds for r in results[n] if r["detector"] == det]))
           for det in DETECTORS}
    headline = "\n".join(
        f"| {det} | {mean_score(det, 'testcases'):.1f} | {own[det]:.1f} | {mean_score(det, 'blind'):.1f} | "
        f"{mean_score(det, 'organiser'):.1f} | {mean_score(det, 'notebook'):.1f} |" for det in DETECTORS)

    # 5. Report
    report_md = f"""# PS-02 held-out evaluation report (V6, the submitted detector)

Regenerate with `python evaluate_all.py`. Every number below comes from that run unless it says otherwise.

## 1. What to trust

| Detector | Our test set | Our generator, {len(OWN_SEEDS)} fresh seeds | Second generator, {len(BLIND_SEEDS)} fresh seeds | Organiser sample | Notebook generator |
| :--- | ---: | ---: | ---: | ---: | ---: |
{headline}

**V6 has no untouched outside test.** The second generator (`scripts/blind_generator.py`) was written after V5 was frozen
and scored once: V5 got 87.0, and that is our only truly blind number. Its kiosk false alarms then led to V6's kiosk
rule, so V6's score on new seeds of that generator is optimistic. The notebook set was used to design V5 and V6 gained
nothing on it. Expect lower scores on other teams' data.

## 2. Leave one attack family out

The submitted detector is a set of rules with no trained weights, so there is nothing to retrain per family; its columns
are its recall on each family. To follow the brief literally we also trained RandomForest (RF) and gradient-boosting
(HGB) models on honest rows plus all other families and tested them on the held-out one. They are not submitted.

{loao_df.to_markdown(index=False)}

The rules were written by people who know these families, so the V6 columns are not a blind test.

## 3. Patterns no generator here produces (`python scripts/stress_tests.py`)

Ten rings or honest groups each. The tests were written by us, some alongside the rule they test.

- **Found:** SIM/payout chains, rotating phone pools, slow use of one account, bursts at one bank branch, and one
  identity re-used from changing PINs (10 of 10 each).
- **Missed:** a daytime fraud farm on one web device in one PIN (0 of 10). It looks exactly like an honest kiosk session.
  V5 caught it, at the price of flagging every honest session. Its applications still get high scores.
- **Honest groups wrongly called rings:** an agent filing loans from one Android phone (10 of 10). Families, web kiosks
  and reissued SIMs: 0 of 10.
- **Hidden identifiers:** hiding a quarter of the identifiers used by fraud drops the mean score from 96.2 to 80.8;
  hiding half drops it to 75.1 (V5: 91.0, 69.5, 59.8).

## 4. Full matrix

{matrix_df.to_markdown(index=False)}

## 5. Our generator across seeds {OWN_SEEDS[0]}-{OWN_SEEDS[-1]} (V6, mean and 95% interval)

- Score: {mean_ci95(seed_df["total_score"])}
- Recall at 2% false-positive rate: {mean_ci95(seed_df["recall_at_2fpr"])}
- Ring precision: {mean_ci95(seed_df["ring_precision"])}
- Ring recall: {mean_ci95(seed_df["ring_recall"])}

## 6. Latency

Budget: under 2 s for a 5,000-row batch and under 15 ms (99th percentile) per application in streaming mode.

- Batch scoring: {batch_s} s (measured on our laptop, excluding Python start-up)
- Streaming (`IncrementalFraudScorer`): mean {inc_stats['mean_ms']} ms, 99th percentile {inc_stats['p99_ms']} ms

The streaming scorer is a simpler method that sees past applications only. On our test set its recall at a 2%
false-positive rate is {inc_recall:.3f}, against {batch_recall:.3f} for the batch detector, which can see the whole file.

## 7. Thresholds and where they came from

| Rule | Value | Basis |
| :--- | :--- | :--- |
| Entity weight | `alpha / log(degree + 5)`; payout 3.0, SIM 2.0, device 1.6 | FRAUDAR damping; ordering is our judgement |
| Same-person link | Fellegi-Sunter probability >= 0.72 in one PIN; near-identical name and birth date (<= 3 days) within 14 days across PINs, groups of 3+ | Judgement |
| Burst | 3-12 linked applications in 3 h, plus several PINs, Android and iOS, or 4+ applications | Organiser sample |
| Branch burst | 5+ applications to one IFSC in 3 h, Poisson p <= 1e-6 against that branch's own rate | Statistical, not tuned |
| Phone pool | 3+ groups of strangers, each sharing one identifier, one PIN, gaps <= 48 h | Stress test |
| Web kiosk | One web device, one PIN, own SIM and account each, one daytime session or spread over 12+ days: not a ring | Second generator |
| Family phone | One surname, one PIN, own SIM and account, no look-alike identities: not a ring | Notebook generator, stress test |
| Reissued SIM | 3-4 strangers, 20+ days between uses, nothing else shared: not a ring | Stress test |

All data is synthetic. None of this is evidence of real-world accuracy.
"""
    (res_dir / "held_out_report.md").write_text(report_md, encoding="utf-8", newline="\n")
    print(loao_df.to_string(index=False))
    print(headline)
    print(seed_df.to_string(index=False))
    print("streaming recall", inc_recall, "batch recall", batch_recall, inc_stats)


if __name__ == "__main__":
    main()
