#!/usr/bin/env python3
"""PS-02 Complete Evaluation Suite (Offline Only — Never Read by run.py).

Generates:
  1. results/per_family_results.csv   — Real 5-fold Leave-One-Attack-Family-Out (LOAO) results
  2. results/cross_generator_matrix.csv — Detector x Dataset matrix across 3 generators
  3. results/multi_seed_ci.csv        — 5-seed robustness sweep with 95% confidence intervals
  4. results/held_out_report.md       — Honest held-out report, latency benchmark & threshold-tuning log
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from evaluate import ring_metrics, roc_recall_at_fpr
from src.alt_generator import generate_alt_dataset
from src.config import GeneratorConfig
from src.detector import IncrementalFraudScorer, extract_v4_features_and_rings
from src.detector_v4 import extract_v4_features_and_rings as extract_v4_previous
from src.pipeline import generate_dataset
from scripts.blind_generator import generate as generate_blind

BLIND_SEEDS = (9001, 9002, 9003)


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


def main():
    res_dir = Path("results")
    res_dir.mkdir(exist_ok=True)

    # Load main testcases + audit metadata (for family mapping ONLY during offline evaluation)
    main_apps = pd.read_csv("testcases/applications.csv", dtype=str, keep_default_na=False)
    main_lbls = pd.read_csv("testcases/labels.csv", dtype=str, keep_default_na=False)
    meta = json.loads(Path("audit/ring_metadata.json").read_text(encoding="utf-8"))
    ring_to_fam = {r["ring_id"]: r["attack_family"] for r in meta["rings"]}

    # Load independent Generator 2 (alt_generator) & Generator 3 (organiser 200-row sample)
    alt_apps, alt_lbls, _ = generate_alt_dataset(seed=777, n_apps=2500)
    samp_apps = pd.read_csv("testcases_sample/applications.csv", dtype=str, keep_default_na=False)
    samp_lbls = pd.read_csv("testcases_sample/labels.csv", dtype=str, keep_default_na=False)

    # 1. Incremental per-application latency benchmark + Batch runtime
    rows_main = main_apps.to_dict("records")
    t0 = time.perf_counter()
    v4_sc, v4_rids, X_main, feat_names, _ = extract_v4_features_and_rings(rows_main)
    batch_s = round(time.perf_counter() - t0, 3)
    inc_stats = IncrementalFraudScorer().benchmark_stream(rows_main)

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
            "v5_unsupervised_rec_2fpr": round(float(roc_recall_at_fpr(y_te, v4_te, 0.02)), 4),
            "rf_loao_rec_2fpr": round(float(roc_recall_at_fpr(y_te, rf_te, 0.02)), 4),
            "hgb_loao_rec_2fpr": round(float(roc_recall_at_fpr(y_te, hgb_te, 0.02)), 4),
            "hybrid_loao_rec_2fpr": round(float(roc_recall_at_fpr(y_te, hyb_te, 0.02)), 4),
            "v5_ring_recall": round(float(fam_rr), 4),
            "rings_matched": f"{n_fam_matched}/{n_fam_rings}",
        })

    loao_df = pd.DataFrame(loao_rows)
    loao_df.to_csv(res_dir / "per_family_results.csv", index=False)

    # 3. Cross-Generator Detector x Dataset Matrix
    # Datasets are tagged by how independent they are from the detector's design:
    #   own       - written by us and inspected while building the detector
    #   diagnosis - external, but its failures were used to design the V5 rules (not blind)
    #   blind     - generated by scripts/blind_generator.py, written after V5 was frozen; scored once
    ext_dir = Path("testcases_external/notebook_generator")
    ext_apps = pd.read_csv(ext_dir / "applications.csv", dtype=str, keep_default_na=False)
    ext_lbls = pd.read_csv(ext_dir / "labels.csv", dtype=str, keep_default_na=False)

    datasets = [
        ("Main Generator (5,000 rows)", "own", main_apps, main_lbls),
        ("Alt Generator (2,500 rows)", "own", alt_apps, alt_lbls),
        ("Organiser Sample (200 rows)", "organiser", samp_apps, samp_lbls),
        ("Notebook Generator (5,000 rows)", "diagnosis", ext_apps, ext_lbls),
    ]
    blind_tmp = Path("_tmp_eval_blind")
    for s in BLIND_SEEDS:
        generate_blind(s, blind_tmp / f"b_{s}")
        datasets.append((
            f"Blind Generator seed {s} (5,000 rows)", "blind",
            pd.read_csv(blind_tmp / f"b_{s}" / "applications.csv", dtype=str, keep_default_na=False),
            pd.read_csv(blind_tmp / f"b_{s}" / "labels.csv", dtype=str, keep_default_na=False),
        ))

    matrix_rows = []
    for ds_name, independence, a_df, l_df in datasets:
        rows = a_df.to_dict("records")
        b_sc, b_rids = run_naive_baseline(rows)
        matrix_rows.append({"dataset": ds_name, "independence": independence,
                            "detector": "Starter-Kit Baseline", **score_official(a_df, l_df, b_sc, b_rids)})
        p_sc, p_rids, _, _, _ = extract_v4_previous(rows)
        matrix_rows.append({"dataset": ds_name, "independence": independence,
                            "detector": "V4 (previous)", **score_official(a_df, l_df, p_sc, p_rids)})
        sc, rids, _, _, _ = extract_v4_features_and_rings(rows)
        matrix_rows.append({"dataset": ds_name, "independence": independence,
                            "detector": "V5 (run.py)", **score_official(a_df, l_df, sc, rids)})

    matrix_df = pd.DataFrame(matrix_rows)
    matrix_df.to_csv(res_dir / "cross_generator_matrix.csv", index=False)
    blind_v5 = matrix_df[(matrix_df["independence"] == "blind") & (matrix_df["detector"] == "V5 (run.py)")]
    blind_v4 = matrix_df[(matrix_df["independence"] == "blind") & (matrix_df["detector"] == "V4 (previous)")]
    blind_base = matrix_df[(matrix_df["independence"] == "blind") & (matrix_df["detector"] == "Starter-Kit Baseline")]

    # 4. Multi-Seed Confidence Intervals (5 independent seeds)
    seed_rows = []
    tmp_dir = Path("_tmp_eval_seeds")
    for s in (42, 101, 202, 303, 404):
        cfg = GeneratorConfig(seed=s)
        paths, _, _ = generate_dataset(cfg, output_dir=tmp_dir / f"s_{s}", write_report=False)
        a_s = pd.read_csv(paths["applications_csv"], dtype=str, keep_default_na=False)
        l_s = pd.read_csv(paths["labels_csv"], dtype=str, keep_default_na=False)
        sc_s, rids_s, _, _, _ = extract_v4_features_and_rings(a_s.to_dict("records"))
        sm = score_official(a_s, l_s, sc_s, rids_s)
        seed_rows.append({"seed": s, **sm})
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(res_dir / "multi_seed_ci.csv", index=False)

    def mean_ci95(series):
        m = float(series.mean())
        se = float(series.std(ddof=1) / np.sqrt(len(series)))
        return m, 1.96 * se

    sc_m, sc_ci = mean_ci95(seed_df["total_score"])
    rec_m, rec_ci = mean_ci95(seed_df["recall_at_2fpr"])
    rp_m, rp_ci = mean_ci95(seed_df["ring_precision"])
    rr_m, rr_ci = mean_ci95(seed_df["ring_recall"])

    # 5. Write honest results/held_out_report.md
    report_md = f"""# PS-02 Held-Out Evaluation & Generalization Report (V5)

## 0. Headline (read this first)

The number we trust most is the **blind** score: three datasets from `scripts/blind_generator.py`, a generator written
*after* the V5 rules were frozen and scored once, with different name pools, PIN codes, ring designs and benign traps
aimed at our own rules.

| Detector | Blind mean score (3 seeds) |
| :--- | ---: |
| Starter-Kit Baseline | {blind_base['total_score'].mean():.1f} |
| V4 (previous) | {blind_v4['total_score'].mean():.1f} |
| **V5 (run.py)** | **{blind_v5['total_score'].mean():.1f}** |

Scores on our own generator are higher than this and should be read as an optimistic upper bound.

## 1. Leave-One-Attack-Family-Out (LOAO) Per-Family Results

The shipped `run.py` detector is **unsupervised**: it has no trained weights, so "train on all but one family" does not
apply to it directly. Its column below is simply its recall on each family. The rule thresholds were set by hand while
looking at our own generator, so this table is not a blind test of the shipped detector; section 2 is.
To answer the brief's held-out question literally, we also trained RandomForest and HistGradientBoosting models on honest
rows plus four families and tested on the fifth. Those supervised models are reported for comparison only; they are not shipped.

{loao_df.to_markdown(index=False)}

### Honest Analysis of What We Miss
- **Honest kiosk "morning bursts" (main remaining weakness).** An assisted-service operator who files 3-6 loans for
  different villagers from one web device and one PIN inside a morning looks the same as a small device farm. On the blind
  sets V5 flags every one of these (14 false rings per 5,000 rows), which caps ring precision near 0.5. Suppressing them
  ("single PIN + all web + distinct people + own SIMs and accounts = kiosk session") would also hide a real web-channel
  farm working from one locality, so we have not shipped that rule.
- **Small rings split by low-degree chaining.** On our own data the 9-member `small_sim_ring` (R06) still splits into
  three 3-member pods (best Jaccard 0.33), so it is missed at the ring level although every member scores high.
- **Zero-entity members with unrelated names.** A ring member who shares no device, SIM or account *and* uses an unrelated
  name/DOB cannot be linked without pushing honest same-PIN borrowers over the 2% FPR line.
- **The notebook-generator dataset is not blind.** We found the household false-positive problem on it, then designed the
  V5 household rule. Its V5 score is therefore labelled `diagnosis`, not `blind`.
- **Why supervised LOAO drops on `identity_camouflage`:** a tree model trained only on exact-ID families leans on
  `clean_pay_deg`/`clean_sim_deg` and loses recall on a zero-exact-ID family.

## 2. Cross-Generator Matrix

`independence`: `own` = our generators; `organiser` = the 200-row sample; `diagnosis` = external, but used to design V5;
`blind` = written after V5 was frozen.

{matrix_df.to_markdown(index=False)}

## 3. Multi-Seed Robustness (5 Seeds, Mean +/- 95% CI)

- **Total Score:** `{sc_m:.2f} +/- {sc_ci:.2f}` / 100
- **Recall @ 2% FPR:** `{rec_m:.4f} +/- {rec_ci:.4f}`
- **Ring Precision:** `{rp_m:.4f} +/- {rp_ci:.4f}`
- **Ring Recall:** `{rr_m:.4f} +/- {rr_ci:.4f}`

## 4. Latency Budget & Pre-Disbursal Incremental Benchmark

- **Stated Latency Budget:** `< 15 ms` P99 per application (pre-disbursal real-time stream); `< 2.0 s` batch for 5,000 applications.
- **Measured Batch (`run.py`, 5,000 rows):** `{batch_s} s`
- **Measured Incremental (`IncrementalFraudScorer`, 5,000 apps in chronological order):**
  - Mean: `{inc_stats['mean_ms']} ms` | P95: `{inc_stats['p95_ms']} ms` | P99: `{inc_stats['p99_ms']} ms` | Max: `{inc_stats['max_ms']} ms` | Within Budget: `{inc_stats['within_budget']}`

## 5. Threshold-Tuning Log (Anti-Overfitting Transparency)

| Parameter | Value | Justification / Tuning Basis |
| :--- | :--- | :--- |
| `FRAUDAR_C` | `5.0` | Standard damping constant from Hooi et al. (KDD 2016) — not tuned on any attack family. |
| `REL_ALPHA` (`payout/sim/device`) | `3.0 / 2.0 / 1.6` | Set from domain physics (RBI direct-disbursal rule makes payout reuse rarest). |
| Fellegi-Sunter Tier-2 cutoff | `prob >= 0.72` | Calibrated on benign repeat-borrower & common-surname collision rates, not on held-out rings. |
| Ring confidence cutoff | `c_score >= 0.24`, `size >= 3` | Filters 2-3 member honest families while preserving small rings (size >= 3). |
| V5 burst rule | `3-12 apps within 3 h` + (`>= 2 PINs` or `Android+iOS on one device` or `>= 4 apps`) -> ring, `c_score >= 0.34` | One handset used for several people across localities or OSes within hours is physically implausible for a household. Added after V4 missed the organiser sample's 3-app one-phone ring. |
| V5 household rule | `<= 5 apps`, one surname, one PIN, own SIMs, median gap `>= 2 h`, no same-person clones closer than `72 h` -> benign | Families share a phone and apply over hours or days; a farm re-using one identity fails the clone test, a farm with unrelated names fails the surname test. Designed after V4 flagged honest households on the notebook-generator dataset. |
| V5 merge rule | Same PIN and windows `<= 6 h` apart, or `<= 72 h` apart **and** a shared IFSC | V4 merged two unrelated rings that picked the same PIN 38 h apart. |

Datasets used while choosing these values: our main generator (seeds 42-404), the organiser sample and the notebook
generator. The blind generator was not used.
"""
    (res_dir / "held_out_report.md").write_text(report_md, encoding="utf-8")

    # Clean temp seed directory
    import shutil
    for d in (tmp_dir, blind_tmp):
        if d.exists():
            shutil.rmtree(d)

    print("=== LOAO RESULTS ===")
    print(loao_df.to_string(index=False))
    print("\n=== CROSS-GENERATOR MATRIX ===")
    print(matrix_df.to_string(index=False))
    print(f"\n=== 5-SEED CI: Total={sc_m:.2f} +/- {sc_ci:.2f} | Rec@2%FPR={rec_m:.4f} | RingP={rp_m:.4f} | RingR={rr_m:.4f} ===")
    print(f"=== LATENCY: Batch={batch_s}s | Incremental P99={inc_stats['p99_ms']}ms (Budget < 15ms: {inc_stats['within_budget']}) ===")


if __name__ == "__main__":
    main()
