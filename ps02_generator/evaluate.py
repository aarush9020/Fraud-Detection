#!/usr/bin/env python3
"""Evaluate PS-02 scores.csv against labels.csv (offline, deterministic).

This script is for local evaluation only. labels.csv must never be passed to
run.py or loaded by the inference detector.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def roc_recall_at_fpr(y_true, scores, target_fpr=0.02):
    """Linearly interpolate ROC TPR at target FPR, grouping tied scores."""
    positives = sum(bool(x) for x in y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Evaluation requires at least one positive and one negative row")
    ordered = sorted(zip(scores, y_true), key=lambda item: item[0], reverse=True)
    points = [(0.0, 0.0)]
    tp = fp = 0
    i = 0
    while i < len(ordered):
        value = ordered[i][0]
        while i < len(ordered) and ordered[i][0] == value:
            if ordered[i][1]:
                tp += 1
            else:
                fp += 1
            i += 1
        points.append((fp / negatives, tp / positives))
    for (f0, t0), (f1, t1) in zip(points, points[1:]):
        if f0 <= target_fpr <= f1:
            if f1 == f0:
                return t1
            ratio = (target_fpr - f0) / (f1 - f0)
            return t0 + ratio * (t1 - t0)
    return points[-1][1]


def ring_metrics(true_by_app, predicted_by_app, threshold=0.5):
    true_groups = defaultdict(set)
    pred_groups = defaultdict(set)
    for app_id, ring_id in true_by_app.items():
        if ring_id:
            true_groups[ring_id].add(app_id)
    for app_id, ring_id in predicted_by_app.items():
        if ring_id:
            pred_groups[ring_id].add(app_id)
    true_sets = list(true_groups.values())
    pred_sets = list(pred_groups.values())
    candidates = []
    for pi, pred in enumerate(pred_sets):
        for ti, truth in enumerate(true_sets):
            union = len(pred | truth)
            jaccard = len(pred & truth) / union if union else 0.0
            if jaccard >= threshold:
                candidates.append((jaccard, pi, ti))
    # Greedy one-to-one matching prevents one predicted ring matching many truths.
    candidates.sort(reverse=True)
    used_pred, used_true = set(), set()
    for _, pi, ti in candidates:
        if pi not in used_pred and ti not in used_true:
            used_pred.add(pi)
            used_true.add(ti)
    precision = len(used_pred) / len(pred_sets) if pred_sets else 0.0
    recall = len(used_true) / len(true_sets) if true_sets else 0.0
    return precision, recall, len(pred_sets), len(true_sets), len(used_true)


def evaluate(applications_path, labels_path, scores_path):
    apps = read_csv(applications_path)
    labels = read_csv(labels_path)
    predictions = read_csv(scores_path)
    for name, rows, required in (
        ("applications", apps, {"application_id"}),
        ("labels", labels, {"application_id", "ring_id"}),
        ("scores", predictions, {"application_id", "fraud_score", "ring_id"}),
    ):
        if not rows:
            raise ValueError(f"{name}.csv is empty")
        missing = required - set(rows[0])
        if missing:
            raise ValueError(f"{name}.csv missing columns: {sorted(missing)}")
    app_ids = [r["application_id"] for r in apps]
    score_ids = [r["application_id"] for r in predictions]
    if len(set(app_ids)) != len(app_ids) or len(set(score_ids)) != len(score_ids):
        raise ValueError("Duplicate application_id found")
    if set(app_ids) != set(score_ids):
        raise ValueError("scores.csv application IDs do not exactly match applications.csv")
    score_by_id = {}
    predicted_ring = {}
    for row in predictions:
        score = float(row["fraud_score"])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Invalid fraud_score for {row['application_id']}: {score}")
        score_by_id[row["application_id"]] = score
        predicted_ring[row["application_id"]] = row["ring_id"].strip()
    true_ring = {r["application_id"]: r["ring_id"].strip() for r in labels}
    unknown = set(true_ring) - set(app_ids)
    if unknown:
        raise ValueError(f"labels.csv contains {len(unknown)} unknown application IDs")
    y = [app_id in true_ring and bool(true_ring[app_id]) for app_id in app_ids]
    scores = [score_by_id[app_id] for app_id in app_ids]
    recall = roc_recall_at_fpr(y, scores, 0.02)
    precision, ring_recall, pred_count, true_count, matched = ring_metrics(
        true_ring, predicted_ring
    )
    return {
        "application_count": len(apps),
        "labelled_fraud_count": sum(y),
        "fraud_rate": sum(y) / len(y),
        "recall_at_2pct_fpr": recall,
        "ring_precision": precision,
        "ring_recall": ring_recall,
        "predicted_ring_count": pred_count,
        "ground_truth_ring_count": true_count,
        "matched_ring_count": matched,
        "ring_jaccard_threshold": 0.5,
        "ring_matching": "greedy one-to-one matching by descending Jaccard overlap",
        "score": 50 * recall + 25 * precision + 25 * ring_recall,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--applications", required=True)
    parser.add_argument("--labels", required=True, help="Ground truth; evaluation only")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args()
    result = evaluate(args.applications, args.labels, args.scores)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
