#!/usr/bin/env python3
"""Basic packaging and output contract checks; not a replacement for the official checker."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_INPUT = ["application_id", "ts", "name", "dob", "pin_code", "device_id",
                  "sim_hash", "payout_account_hash", "ifsc", "amount", "channel"]
REQUIRED_OUTPUT = ["application_id", "fraud_score", "ring_id"]


def main():
    problems = []
    for relative in ("run.py", "evaluate.py", "requirements.txt", "README.md", "tests", "report/summary.md"):
        if not (ROOT / relative).exists():
            problems.append(f"Missing required project item: {relative}")
    app_path = ROOT / "testcases/applications.csv"
    label_path = ROOT / "testcases/labels.csv"
    for path, expected in ((app_path, REQUIRED_INPUT), (label_path, ["application_id", "ring_id"])):
        if not path.exists():
            problems.append(f"Missing test case file: {path.relative_to(ROOT)}")
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            if header != expected:
                problems.append(f"Unexpected header in {path.name}: {header}")
    if problems:
        print("SUBMISSION CHECK: FAILED")
        print("\n".join(f"- {p}" for p in problems))
        return 1
    print("SUBMISSION CHECK: PASSED (basic local checks only)")
    print("Run the official PS-02 checker separately before submission.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
