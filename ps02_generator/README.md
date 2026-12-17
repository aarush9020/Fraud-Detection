# PS-02 Synthetic Loan Application & Fraud-Ring Generator

Deterministic, research-driven synthetic dataset generator for **Build for Billions PS-02** (seed `42`, pure Python standard library). Produces **5,000** loan applications across an **89-day window** (2026-09-01 to 2026-11-28) with **11 coordinated fraud rings** (`R01`–`R11`, **5.84%** prevalence / 292 ring members) embedded inside realistic legitimate entity-sharing traffic.

## Attack Families
1. **Shared payout accounts** (`R01`–`R03`): fan-in payout hub, mule payout rotation, and split-IFSC payout cluster.
2. **Device/SIM farms** (`R04`–`R06`): device farm rotating SIMs, SIM farm rotating devices, and hybrid 3×3 device-SIM farm.
3. **Temporal bursts** (`R07`–`R09`): 36-hour flash burst, multi-channel micro-bursts, and weekly staggered waves.
4. **AML multi-relational graphs** (`R10`–`R11`): AMLSim-inspired scatter-gather cycle and bipartite bridge ring with FRAUDAR/CARE-GNN feature and relation camouflage.

Legitimate hard negatives include households (shared PIN/payout/phone), loan-agent kiosks (shared devices, distinct borrowers), and dual-SIM phone upgrades so naive single-feature or degree-threshold rules fail.

## Usage
```bash
python generate.py --config configs/default_config.json --out .
python ../bfb_checker.py --problem PS-02 --repo . --run
```

## Layout
- `configs/default_config.json` — seed, window, rings, camouflage, and validation rules.
- `src/` — modular pipeline (`config`, `entities`, `applicant`, `temporal`, `legitimate`, `fraud_rings`, `camouflage`, `assembler`, `validator`, `exporter`, `pipeline`).
- `testcases/applications.csv` — 5,000 rows, 11 schema columns (no label leakage).
- `testcases/labels.csv` — 292 ring-member rows (`application_id`, `ring_id`).
- `audit/ring_metadata.json` — internal diagnostics kept separate from `testcases/`.
- `generation_report.txt` — schema checks, degree stats, connected components, and single-feature ROC-AUC.
- `docs/research_notes.md` — AMLSim, FRAUDAR, and CARE-GNN design references.
