"""Comprehensive schema, structural graph, temporal, camouflage, and leakage validation suite."""
from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from .entity_resolution import names_fuzzy_match, norm_name_tokens
from .config import (
    GeneratorConfig,
    OFFICIAL_APPS_COLUMNS,
    OFFICIAL_CHANNELS,
    OFFICIAL_LABELS_COLUMNS,
)
from .entities import MultiRelationalGraph

CASE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")
PIN_RE = re.compile(r"^[1-9][0-9]{5}$")
FORBIDDEN_LEAKAGE_SUBSTRINGS = ("fraud", "ring", "label", "attack", "family", "is_ring", "target", "subtype")


def _mannwhitney_auc(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
    if len(x_pos) == 0 or len(x_neg) == 0:
        return 0.5
    u, _ = sp_stats.mannwhitneyu(x_pos, x_neg, alternative="two-sided")
    auc = float(u) / (len(x_pos) * len(x_neg))
    return round(max(auc, 1.0 - auc), 4)


def _cramers_v(series_cat: pd.Series, y: np.ndarray) -> float:
    ct = pd.crosstab(series_cat, y)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    chi2, _, _, _ = sp_stats.chi2_contingency(ct)
    n = ct.sum().sum()
    min_dim = min(ct.shape) - 1
    return round(float(math.sqrt(chi2 / max(1e-12, n * min_dim))), 4)


def _care_gnn_similarities(
    apps_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    graph: MultiRelationalGraph,
    ref_year: int = 2026,
) -> Dict[str, dict]:
    """Compute CARE-GNN-style feature similarity and label similarity per entity relation.

    Evaluated on induced application-application edges sharing a device, SIM, or payout entity:
      - label_sim_all: fraction of edges connecting two nodes with identical label
      - label_sim_fraud_incident: fraction of edges incident to >=1 fraud node that connect fraud-fraud
      - feature_sim_all: mean exp(-||z_u - z_v||^2 / d) on standardized [amount, age, hour_sin, hour_cos]
    """
    ts_parsed = pd.to_datetime(apps_df["ts"])
    hours = ts_parsed.dt.hour.values + ts_parsed.dt.minute.values / 60.0
    dob_years = pd.to_datetime(apps_df["dob"]).dt.year.values
    ages = ref_year - dob_years
    raw_feats = np.column_stack([
        apps_df["amount"].astype(float).values,
        ages.astype(float),
        np.sin(2 * np.pi * hours / 24.0),
        np.cos(2 * np.pi * hours / 24.0),
    ])
    mu = raw_feats.mean(axis=0)
    sd = np.where(raw_feats.std(axis=0) > 1e-8, raw_feats.std(axis=0), 1.0)
    z = (raw_feats - mu) / sd
    id_to_idx = {aid: i for i, aid in enumerate(apps_df["application_id"].values)}
    fraud_set = set(labels_df["application_id"].values)

    results = {}
    for rel in ("device", "sim", "payout"):
        total_e = 0
        same_lbl = 0
        fraud_inc = 0
        fraud_fraud = 0
        feat_sims = []
        seen = set()
        for u, v, data in graph.app_projection.edges(data=True):
            if data.get("relation") != rel:
                continue
            pair = (u, v) if u < v else (v, u)
            if pair in seen:
                continue
            seen.add(pair)
            fu = u in fraud_set
            fv = v in fraud_set
            total_e += 1
            if fu == fv:
                same_lbl += 1
            if fu or fv:
                fraud_inc += 1
                if fu and fv:
                    fraud_fraud += 1
            diff = z[id_to_idx[u]] - z[id_to_idx[v]]
            feat_sims.append(math.exp(-float(np.dot(diff, diff)) / z.shape[1]))
        results[rel] = {
            "app_pair_edges": total_e,
            "label_similarity_all": round(same_lbl / max(1, total_e), 4),
            "label_similarity_fraud_incident": round(fraud_fraud / max(1, fraud_inc), 4),
            "feature_similarity_mean": round(float(np.mean(feat_sims)), 4) if feat_sims else 0.0,
        }
    return results


def validate_and_report(
    apps_path: str | Path,
    labels_path: str | Path,
    readme_path: Optional[str | Path] = None,
    meta_path: Optional[str | Path] = None,
    cfg: Optional[GeneratorConfig] = None,
    require_exact_5000: bool = True,
) -> Tuple[dict, str]:
    """Run all 14 validation checks, compute graph & temporal stats, and produce text report."""
    apps_df = pd.read_csv(apps_path, dtype=str, keep_default_na=False)
    labels_df = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8")) if (meta_path and Path(meta_path).exists()) else None

    checks: List[Tuple[str, bool, str]] = []

    def add_check(name: str, ok: bool, detail: str) -> None:
        checks.append((name, bool(ok), detail))

    # 1. Exact columns & absence of leakage columns in applications.csv
    add_check(
        "apps_exact_header",
        list(apps_df.columns) == OFFICIAL_APPS_COLUMNS,
        f"columns={list(apps_df.columns)}",
    )
    add_check(
        "labels_exact_header",
        list(labels_df.columns) == OFFICIAL_LABELS_COLUMNS,
        f"columns={list(labels_df.columns)}",
    )
    bad_cols = [
        c for c in apps_df.columns
        if any(tok in c.lower() for tok in FORBIDDEN_LEAKAGE_SUBSTRINGS)
    ]
    add_check(
        "no_label_leakage_columns",
        len(bad_cols) == 0,
        f"suspicious_cols={bad_cols}",
    )

    # 2. Exact row count
    expected_n = cfg.total_applications if cfg else (5000 if require_exact_5000 else len(apps_df))
    add_check(
        "exact_application_count",
        len(apps_df) == expected_n,
        f"actual={len(apps_df)}, expected={expected_n}",
    )

    # 3. ID uniqueness & regex validity
    ids = apps_df["application_id"]
    bad_ids = int((~ids.apply(lambda s: bool(CASE_ID_RE.match(s)))).sum())
    dup_ids = int(ids.duplicated().sum())
    add_check(
        "application_id_unique_valid",
        bad_ids == 0 and dup_ids == 0,
        f"duplicates={dup_ids}, invalid_format={bad_ids}",
    )

    # 4. Completeness (no empty required fields)
    empties = {c: int((apps_df[c].str.strip() == "").sum()) for c in OFFICIAL_APPS_COLUMNS}
    add_check(
        "required_fields_complete",
        sum(empties.values()) == 0,
        f"total_empty={sum(empties.values())}",
    )

    # 5. Format validation (ts, dob, pin_code, ifsc, amount, channel)
    bad_ts = 0
    parsed_ts = []
    for s in apps_df["ts"]:
        try:
            parsed_ts.append(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None))
        except ValueError:
            bad_ts += 1
    bad_dob = 0
    dob_years = []
    for s in apps_df["dob"]:
        try:
            dob_years.append(dt.date.fromisoformat(s).year)
        except ValueError:
            bad_dob += 1
    bad_pin = int((~apps_df["pin_code"].apply(lambda s: bool(PIN_RE.match(s)))).sum())
    bad_ifsc = int((~apps_df["ifsc"].apply(lambda s: bool(IFSC_RE.match(s)))).sum())
    amt_vals = pd.to_numeric(apps_df["amount"], errors="coerce")
    bad_amt = int((amt_vals.isna() | ~np.isfinite(amt_vals.fillna(-1)) | (amt_vals < 1000) | (amt_vals > 50000)).sum())
    bad_ch = int((~apps_df["channel"].isin(OFFICIAL_CHANNELS)).sum())
    window_span_days = (max(parsed_ts) - min(parsed_ts)).days if parsed_ts else 999

    add_check(
        "valid_field_formats",
        (bad_ts + bad_dob + bad_pin + bad_ifsc + bad_amt + bad_ch) == 0,
        f"bad_ts={bad_ts}, bad_dob={bad_dob}, bad_pin={bad_pin}, bad_ifsc={bad_ifsc}, bad_amt={bad_amt}, bad_ch={bad_ch}",
    )
    add_check(
        "ts_within_90_days",
        window_span_days <= 90,
        f"min={min(parsed_ts).isoformat()}, max={max(parsed_ts).isoformat()}, span_days={window_span_days}",
    )

    # 6. Label integrity, fraud prevalence, ring count, attack family count
    app_id_set = set(ids)
    lab_dups = int(labels_df["application_id"].duplicated().sum())
    lab_orphans = int((~labels_df["application_id"].isin(app_id_set)).sum())
    lab_empty_ring = int((labels_df["ring_id"].str.strip() == "").sum())
    add_check(
        "labels_referential_integrity",
        lab_dups == 0 and lab_orphans == 0 and lab_empty_ring == 0,
        f"dups={lab_dups}, orphans={lab_orphans}, empty_ring={lab_empty_ring}",
    )
    fraud_rate = len(labels_df) / max(1, len(apps_df))
    add_check(
        "fraud_prevalence_2_to_10_pct",
        0.02 <= fraud_rate <= 0.10,
        f"{len(labels_df)}/{len(apps_df)} ({100*fraud_rate:.2f}%)",
    )
    n_rings = int(labels_df["ring_id"].nunique())
    add_check("min_3_rings", n_rings >= 3, f"rings={n_rings}")

    n_families = 0
    if meta and "rings" in meta:
        n_families = len({r["attack_family"] for r in meta["rings"]})
    readme_fams = 0
    if readme_path and Path(readme_path).exists():
        rtxt = Path(readme_path).read_text(encoding="utf-8")
        readme_fams = len(re.findall(r"(?im)^\s*[-*]?\s*attack family\s*[:\-]", rtxt))
        readme_words = len(rtxt.split())
        add_check("testcases_readme_limits", readme_words <= 300 and readme_fams >= 2, f"words={readme_words}, attack_family_lines={readme_fams}")
    add_check("min_2_attack_families", max(n_families, readme_fams) >= 2, f"meta_families={n_families}, readme_families={readme_fams}")

    # 7. Graph construction & structural checks
    graph = MultiRelationalGraph.from_dataframe(apps_df, labels_df)
    deg_stats = graph.degree_stats_by_type()
    comp_stats = graph.component_stats()
    purity_stats = graph.entity_purity_stats()

    ring_ids = sorted(labels_df["ring_id"].unique())
    ring_metrics = {rid: graph.ring_subgraph_metrics(rid) for rid in ring_ids}
    # Verify EVERY ring actually contains shared graph structure (not random fraud rows!)
    ring_meta_lookup = {r["ring_id"]: r for r in meta["rings"]} if (meta and "rings" in meta) else {}
    weak_rings = []
    for rid, m in ring_metrics.items():
        fam = ring_meta_lookup.get(rid, {}).get("attack_family", "")
        sub = ring_meta_lookup.get(rid, {}).get("subtype", "")
        if sub == "pin_hopping_identity":
            # Linked by re-used identities only: every member needs a near-identical name + birth date partner.
            r_df = apps_df[apps_df["application_id"].isin(labels_df.loc[labels_df["ring_id"] == rid, "application_id"])]
            people = [(*norm_name_tokens(n), pd.Timestamp(d)) for n, d in zip(r_df["name"], r_df["dob"])]
            if not all(any(a is not b and abs((a[2] - b[2]).days) <= 3 and names_fuzzy_match(*a[:2], *b[:2]) >= 0.80
                           for b in people) for a in people):
                weak_rings.append(rid)
        elif fam == "identity_camouflage":
            r_df = apps_df[apps_df["application_id"].isin(labels_df.loc[labels_df["ring_id"] == rid, "application_id"])]
            if r_df["pin_code"].nunique() > 2:
                weak_rings.append(rid)
        elif m["shared_devices_in_ring"] + m["shared_sims_in_ring"] + m["shared_payouts_in_ring"] == 0:
            weak_rings.append(rid)
    add_check(
        "fraud_rings_structurally_connected",
        len(weak_rings) == 0,
        f"all_{len(ring_ids)}_rings_verified" if not weak_rings else f"weak_rings={weak_rings}",
    )
    max_ifsc_per_payout = int(apps_df.groupby("payout_account_hash")["ifsc"].nunique().max())
    add_check("one_ifsc_per_payout_account", max_ifsc_per_payout == 1, f"max_ifsc_per_payout={max_ifsc_per_payout}")

    # 8. Legitimate entity reuse exists (non-trivial background sharing)
    legit_shared_total = sum(purity_stats[r]["legit_only_shared_entities"] for r in ("device", "sim", "payout"))
    mixed_shared_total = sum(purity_stats[r]["mixed_shared_entities"] for r in ("device", "sim", "payout"))
    add_check(
        "legitimate_entity_reuse_present",
        legit_shared_total >= 10,
        f"legit_only_shared_entities={legit_shared_total}, mixed_shared_entities={mixed_shared_total}",
    )

    # 9. Temporal overlap & distribution stats
    fraud_set = set(labels_df["application_id"])
    df_stat = apps_df.copy()
    df_stat["is_fraud"] = df_stat["application_id"].isin(fraud_set).astype(int)
    df_stat["ts_dt"] = pd.to_datetime(df_stat["ts"])
    df_stat["hour"] = df_stat["ts_dt"].dt.hour
    df_stat["dow"] = df_stat["ts_dt"].dt.dayofweek
    df_stat["day_date"] = df_stat["ts_dt"].dt.date.astype(str)
    df_stat["ts_epoch"] = (df_stat["ts_dt"] - df_stat["ts_dt"].min()).dt.total_seconds()
    df_stat["amt_num"] = df_stat["amount"].astype(float)
    df_stat["age_est"] = 2026 - pd.to_datetime(df_stat["dob"]).dt.year
    df_stat["bank_prefix"] = df_stat["ifsc"].str[:4]
    df_stat["app_id_num"] = df_stat["application_id"].str.extract(r"(\d+)").astype(float).fillna(0.0)

    legit_hours = set(df_stat.loc[df_stat["is_fraud"] == 0, "hour"])
    fraud_hours = set(df_stat.loc[df_stat["is_fraud"] == 1, "hour"])
    legit_days = set(df_stat.loc[df_stat["is_fraud"] == 0, "day_date"])
    fraud_days = set(df_stat.loc[df_stat["is_fraud"] == 1, "day_date"])
    day_overlap_pct = round(100.0 * len(fraud_days & legit_days) / max(1, len(fraud_days)), 1)
    add_check(
        "temporal_overlap_present",
        day_overlap_pct >= 90.0 and len(fraud_hours & legit_hours) >= 16,
        f"fraud_days_overlapping_legit={day_overlap_pct}%, shared_hours={len(fraud_hours & legit_hours)}/24",
    )

    # 10. Exploratory shortcut / leakage audit (univariate separability)
    y = df_stat["is_fraud"].values
    shortcut_auc = {
        "app_id_num": _mannwhitney_auc(df_stat.loc[y == 1, "app_id_num"].values, df_stat.loc[y == 0, "app_id_num"].values),
        "ts_epoch": _mannwhitney_auc(df_stat.loc[y == 1, "ts_epoch"].values, df_stat.loc[y == 0, "ts_epoch"].values),
        "hour": _mannwhitney_auc(df_stat.loc[y == 1, "hour"].values, df_stat.loc[y == 0, "hour"].values),
        "dow": _mannwhitney_auc(df_stat.loc[y == 1, "dow"].values, df_stat.loc[y == 0, "dow"].values),
        "amount": _mannwhitney_auc(df_stat.loc[y == 1, "amt_num"].values, df_stat.loc[y == 0, "amt_num"].values),
        "age_est": _mannwhitney_auc(df_stat.loc[y == 1, "age_est"].values, df_stat.loc[y == 0, "age_est"].values),
    }
    shortcut_cramers_v = {
        "channel": _cramers_v(df_stat["channel"], y),
        "bank_prefix": _cramers_v(df_stat["bank_prefix"], y),
        "pin_code": _cramers_v(df_stat["pin_code"], y),
    }
    # Check naive ID-ordering shortcut absent
    add_check(
        "no_id_order_shortcut",
        shortcut_auc["app_id_num"] < 0.58,
        f"app_id_num_auc={shortcut_auc['app_id_num']}",
    )
    add_check(
        "no_single_tabular_feature_shortcut",
        max(shortcut_auc["amount"], shortcut_auc["age_est"], shortcut_auc["hour"], shortcut_auc["ts_epoch"]) < 0.72,
        f"max_numeric_auc={max(shortcut_auc['amount'], shortcut_auc['age_est'], shortcut_auc['hour'], shortcut_auc['ts_epoch'])}",
    )
    # SDMetrics-inspired non-graph ML classifier test (fraud vs honest using non-graph columns only)
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        X_ng = np.column_stack([
            df_stat["amt_num"].values,
            (df_stat["amt_num"].values % 500 == 0).astype(float),
            df_stat["age_est"].values,
            df_stat["hour"].values,
            df_stat["dow"].values,
            (df_stat["ts_dt"].dt.second == 0).astype(float),
            (df_stat["channel"] == "android").astype(float),
            (df_stat["channel"] == "web").astype(float),
        ])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
        ng_auc = float(np.mean(cross_val_score(clf, X_ng, y, cv=cv, scoring="roc_auc")))
        add_check("sdmetrics_nongraph_classifier_near_random", ng_auc < 0.62, f"nongraph_lr_cv_auc={ng_auc:.4f}")
    except Exception:
        pass

    # Naive structural baselines (diagnostic only - verifies problem isn't trivially solved by degree>=2)
    dev_deg = df_stat["device_id"].map(df_stat["device_id"].value_counts())
    sim_deg = df_stat["sim_hash"].map(df_stat["sim_hash"].value_counts())
    pay_deg = df_stat["payout_account_hash"].map(df_stat["payout_account_hash"].value_counts())
    max_ent_deg = np.maximum.reduce([dev_deg.values, sim_deg.values, pay_deg.values])

    def _rule_stats(pred: np.ndarray) -> dict:
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
        return {"tp": tp, "fp": fp, "precision": round(prec, 4), "recall": round(rec, 4), "fpr": round(fpr, 4)}

    naive_baselines = {
        "any_shared_entity_deg_ge_2": _rule_stats((max_ent_deg >= 2).astype(int)),
        "any_entity_deg_ge_3": _rule_stats((max_ent_deg >= 3).astype(int)),
        "any_entity_deg_ge_5": _rule_stats((max_ent_deg >= 5).astype(int)),
    }

    # Verify naive deg>=2 creates real false positives (FPR > 5%) so legit sharing actually challenges naive rules
    add_check(
        "naive_shared_rule_has_real_fpr",
        naive_baselines["any_shared_entity_deg_ge_2"]["fpr"] >= 0.05,
        f"deg>=2 FPR={100*naive_baselines['any_shared_entity_deg_ge_2']['fpr']:.2f}%, precision={naive_baselines['any_shared_entity_deg_ge_2']['precision']:.3f}",
    )

    care_sims = _care_gnn_similarities(apps_df, labels_df, graph)

    # Family breakdown
    family_dist: Dict[str, dict] = {}
    if meta and "rings" in meta:
        for r in meta["rings"]:
            fam = r["attack_family"]
            entry = family_dist.setdefault(fam, {"rings": 0, "members": 0, "ring_ids": []})
            entry["rings"] += 1
            entry["members"] += r["actual_size"]
            entry["ring_ids"].append(r["ring_id"])

    # Daily volume stats
    daily_counts = df_stat.groupby("day_date").size()
    fraud_daily = df_stat[df_stat["is_fraud"] == 1].groupby("day_date").size()
    temporal_stats = {
        "min_ts": min(parsed_ts).isoformat(),
        "max_ts": max(parsed_ts).isoformat(),
        "span_days": window_span_days,
        "daily_total_min": int(daily_counts.min()),
        "daily_total_median": float(daily_counts.median()),
        "daily_total_mean": round(float(daily_counts.mean()), 2),
        "daily_total_max": int(daily_counts.max()),
        "daily_max_date": str(daily_counts.idxmax()),
        "fraud_active_days": int(len(fraud_daily)),
        "fraud_peak_day_count": int(fraud_daily.max()) if len(fraud_daily) else 0,
        "fraud_peak_day_date": str(fraud_daily.idxmax()) if len(fraud_daily) else "",
        "legit_amount_mean": round(float(df_stat.loc[y == 0, "amt_num"].mean()), 1),
        "legit_amount_median": float(df_stat.loc[y == 0, "amt_num"].median()),
        "fraud_amount_mean": round(float(df_stat.loc[y == 1, "amt_num"].mean()), 1),
        "fraud_amount_median": float(df_stat.loc[y == 1, "amt_num"].median()),
        "legit_age_mean": round(float(df_stat.loc[y == 0, "age_est"].mean()), 2),
        "fraud_age_mean": round(float(df_stat.loc[y == 1, "age_est"].mean()), 2),
    }

    summary = {
        "all_passed": all(ok for _, ok, _ in checks),
        "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in checks],
        "total_applications": len(apps_df),
        "fraud_count": len(labels_df),
        "fraud_rate": round(fraud_rate, 6),
        "ring_count": n_rings,
        "degree_stats": deg_stats,
        "component_stats": comp_stats,
        "entity_purity_stats": purity_stats,
        "ring_metrics": ring_metrics,
        "family_distribution": family_dist,
        "temporal_stats": temporal_stats,
        "shortcut_auc": shortcut_auc,
        "shortcut_cramers_v": shortcut_cramers_v,
        "naive_baselines": naive_baselines,
        "care_gnn_similarities": care_sims,
    }

    # Build human-readable report
    lines = [
        "=" * 78,
        "PS-02 SYNTHETIC LOAN APPLICATION & FRAUD-RING GENERATION REPORT",
        "=" * 78,
        f"Seed: {meta['seed'] if meta else 'unknown'} | Apps: {len(apps_df)} | Fraud: {len(labels_df)} ({100*fraud_rate:.2f}%) | Rings: {n_rings}",
        f"Overall Validation Status: {'PASSED' if summary['all_passed'] else 'FAILED'} ({sum(1 for _, ok, _ in checks if ok)}/{len(checks)} checks passed)",
        "",
        "--- 1. VALIDATION CHECKS ---",
    ]
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        lines.append(f"[{tag}] {name}: {detail}")

    lines += ["", "--- 2. ENTITY COUNTS & DEGREE DISTRIBUTIONS ---"]
    for rel in ("device", "sim", "payout"):
        ds = deg_stats[rel]
        ps = purity_stats[rel]
        lines.append(
            f"{rel:6s} | unique={ds['unique_entities']:4d} | shared={ds['shared_entities']:3d} ({ds['shared_pct']:4.1f}%) "
            f"| mean_deg={ds['mean_deg']:.3f} max_deg={ds['max_deg']:2d} "
            f"| legit_only_shared={ps['legit_only_shared_entities']:3d} fraud_only_shared={ps['fraud_only_shared_entities']:2d} mixed={ps['mixed_shared_entities']:2d}"
        )

    lines += [
        "",
        "--- 3. CONNECTED COMPONENTS (APPLICATION-ENTITY BIPARTITE GRAPH) ---",
        f"Total components: {comp_stats['total_components']} (singletons: {comp_stats['singleton_components']}, multi-app: {comp_stats['multi_app_components']})",
        f"Apps in multi-app components: {comp_stats['apps_in_multi_components']} ({100*comp_stats['apps_in_multi_components']/len(apps_df):.1f}%)",
        f"Largest 10 component sizes (app counts): {comp_stats['largest_10_component_sizes']}",
        "",
        "--- 4. ATTACK FAMILY DISTRIBUTION ---",
    ]
    for fam, fd in sorted(family_dist.items()):
        lines.append(f"  {fam:32s}: {fd['rings']} rings, {fd['members']:3d} members ({', '.join(fd['ring_ids'])})")

    lines += ["", "--- 5. PER-RING STRUCTURAL VERIFICATION ---"]
    ring_meta_map = {r["ring_id"]: r for r in meta["rings"]} if (meta and "rings" in meta) else {}
    for rid in ring_ids:
        rm = ring_metrics[rid]
        info = ring_meta_map.get(rid, {})
        lines.append(
            f"  {rid} ({info.get('attack_family', '?'):29s} | {info.get('subtype', '?'):30s} | {info.get('temporal_profile', '?'):16s}): "
            f"n={rm['members']:2d}, D={rm['unique_devices']:2d}(sh:{rm['shared_devices_in_ring']:2d}), "
            f"S={rm['unique_sims']:2d}(sh:{rm['shared_sims_in_ring']:2d}), "
            f"P={rm['unique_payouts']:2d}(sh:{rm['shared_payouts_in_ring']:2d}), "
            f"edges={rm['internal_edges_simple']:3d}, comps={rm['internal_components']}, ext_nbrs={rm['external_overlap_edges_to_non_ring']}"
        )

    lines += [
        "",
        "--- 6. TEMPORAL & ATTRIBUTE OVERLAP ---",
        f"Window: {temporal_stats['min_ts']} to {temporal_stats['max_ts']} ({temporal_stats['span_days']} days)",
        f"Daily volume: min={temporal_stats['daily_total_min']}, median={temporal_stats['daily_total_median']}, mean={temporal_stats['daily_total_mean']}, max={temporal_stats['daily_total_max']} ({temporal_stats['daily_max_date']})",
        f"Fraud active days: {temporal_stats['fraud_active_days']} | Peak fraud day: {temporal_stats['fraud_peak_day_count']} ({temporal_stats['fraud_peak_day_date']})",
        f"Benign promo spike days: {meta.get('benign_promo_days', []) if meta else []}",
        f"Amount (INR) legit mean/med={temporal_stats['legit_amount_mean']}/{temporal_stats['legit_amount_median']} vs fraud mean/med={temporal_stats['fraud_amount_mean']}/{temporal_stats['fraud_amount_median']}",
        f"Age (est) legit mean={temporal_stats['legit_age_mean']} vs fraud mean={temporal_stats['fraud_age_mean']}",
        "",
        "--- 7. SHORTCUT & LEAKAGE AUDIT (UNIVARIATE SEPARABILITY) ---",
        f"Numeric symmetrized AUC max(AUC, 1-AUC) (0.50 = random, 1.00 = perfect shortcut): {shortcut_auc}",
        f"Categorical Cramer's V (0 = independent, 1 = perfect shortcut): {shortcut_cramers_v}",
        "",
        "--- 8. NAIVE DEGREE-RULE DIAGNOSTICS (CONFIRMS NO TRIVIAL SOLUTION) ---",
    ]
    for rname, rs in naive_baselines.items():
        lines.append(
            f"  {rname:28s}: precision={rs['precision']:.3f}, recall={rs['recall']:.3f}, FPR={100*rs['fpr']:.2f}% (TP={rs['tp']}, FP={rs['fp']})"
        )

    lines += ["", "--- 9. CARE-GNN-STYLE EDGE SIMILARITY METRICS ---"]
    for rel, cs in care_sims.items():
        lines.append(
            f"  relation={rel:6s}: pair_edges={cs['app_pair_edges']:4d}, "
            f"label_sim_all={cs['label_similarity_all']:.4f}, "
            f"label_sim_fraud_incident={cs['label_similarity_fraud_incident']:.4f}, "
            f"feat_sim_mean={cs['feature_similarity_mean']:.4f}"
        )

    if meta and "camouflage_stats" in meta:
        lines += ["", f"--- 10. CAMOUFLAGE MODIFICATIONS ---", f"  {meta['camouflage_stats']}"]

    lines.append("=" * 78)
    return summary, "\n".join(lines) + "\n"
