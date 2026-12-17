#!/usr/bin/env python3
"""CLI entry point for the PS-02 synthetic loan application and fraud-ring generator."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import GeneratorConfig
from src.pipeline import generate_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate PS-02 synthetic loan application dataset.")
    ap.add_argument("--config", type=str, default=None, help="Path to JSON config file.")
    ap.add_argument("--output-dir", type=str, default=".", help="Directory receiving testcases/, audit/, report.")
    ap.add_argument("--seed", type=int, default=None, help="Override random seed.")
    ap.add_argument("--total", type=int, default=None, help="Override total applications.")
    ap.add_argument("--fraud-rate", type=float, default=None, help="Override target fraud rate (0.02-0.10).")
    ap.add_argument("--save-config", type=str, default=None, help="Optional path to dump resolved config JSON.")
    args = ap.parse_args()

    if args.config:
        cfg = GeneratorConfig.from_json(args.config)
    else:
        cfg = GeneratorConfig()

    if args.seed is not None:
        cfg.seed = args.seed
    if args.total is not None:
        cfg.total_applications = args.total
        cfg.rings = []
        cfg.__post_init__()
    if args.fraud_rate is not None:
        cfg.target_fraud_rate = args.fraud_rate
        cfg.rings = []
        cfg.__post_init__()

    if args.save_config:
        cfg.save_json(args.save_config)

    paths, summary, report_text = generate_dataset(cfg, output_dir=Path(args.output_dir), write_report=True)
    print(report_text)
    print("Exported files:")
    for k, v in paths.items():
        print(f"  {k}: {v}")
    if not summary["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
