#!/usr/bin/env python3
"""Build for Billions PS-02 inference entry point.

Usage: python run.py --input applications.csv --output scores.csv
The input is applications.csv only; labels are never read.
"""
import argparse
import csv
import sys
from pathlib import Path

from src.detector import score_applications

REQUIRED = ["application_id", "ts", "name", "dob", "pin_code", "device_id",
            "sim_hash", "payout_account_hash", "ifsc", "amount", "channel"]


def main():
    parser = argparse.ArgumentParser(description="PS-02 graph-based fraud detector")
    parser.add_argument("--input", required=True, help="Path to applications.csv")
    parser.add_argument("--output", required=True, help="Path to scores.csv")
    args = parser.parse_args()

    with open(args.input, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != REQUIRED:
            raise SystemExit("Input columns do not match the official PS-02 schema/order")
        rows = list(reader)

    scores, rings = score_applications(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["application_id", "fraud_score", "ring_id"])
        for row, score, ring in zip(rows, scores, rings):
            writer.writerow([row["application_id"], f"{score:.6f}", ring])


if __name__ == "__main__":
    main()
