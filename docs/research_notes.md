# Research Notes & Design Rationale (PS-02 Generator)

## Core Papers & Methods Applied

### 1. AMLSim (IBM Research / Suzumura et al.)
- **Principle:** Subgraph-first synthetic financial crime generation embedded inside realistic background traffic.
- **How applied here (`src/fraud_rings.py`):** Instead of randomly perturbing rows, each ring (`R01`–`R13`) is instantiated as an explicit multi-entity subgraph (`device_id`, `sim_hash`, `payout_account_hash`, `ifsc`, `pin_code`) over a configurable temporal profile (`distributed`, `staggered`, `flash_burst`, `micro_bursts`, `weekly_waves`). `R10` explicitly implements a scatter-gather / layered cycle motif where per-node degrees stay moderate.

### 2. FRAUDAR (Hooi et al., KDD 2016)
- **Principle:** Fraudsters evade naive bipartite density detectors by adding camouflage edges toward benign/popular nodes.
- **How applied here (`src/camouflage.py`, `src/legitimate.py`):**
  - Rings inject sparse overlap with legitimate `pin_code` and `ifsc` pools, plus controlled low-probability bridges to benign devices/payouts.
  - Background legitimate traffic includes **households** (shared PIN/payout/phone), **loan-agent kiosks** (high-degree legitimate devices), and **dual-SIM / phone upgrades** so raw degree cutoffs yield false positives.

### 3. CARE-GNN (Dou et al., CIKM 2020)
- **Principle:** Real-world fraudsters exhibit both **feature camouflage** (mimicking benign attributes) and **relation camouflage** (connecting across mixed contexts).
- **How applied here (`src/camouflage.py`):**
  - Fraud amounts are blended back toward the empirical legitimate lognormal INR distribution with mild jitter.
  - Channels are partially blended toward the global `Android` / `Web` / `iOS` mix.
  - Off-hour burst timestamps are partially shifted into realistic business hours (09:00–21:59 IST).

## Anti-Leakage Design
- Public submission (`testcases/applications.csv`) contains strictly the 11 required schema columns: `application_id`, `ts`, `name`, `dob`, `pin_code`, `device_id`, `sim_hash`, `payout_account_hash`, `ifsc`, `amount`, `channel`.
- `application_id` (`APP00001`–`APP05000`) is assigned **after** merging and randomly shuffling legitimate and fraud records, so neither row order nor ID reveals a ring.
- `testcases/labels.csv` holds **ring members only** (`application_id`, `ring_id`).
- Internal diagnostic metadata (`audit/ring_metadata.json`) is strictly separated from `testcases/`.
- `src/validator.py` runs Mann-Whitney ROC-AUC checks on non-graph features (`application_id_order`, `amount`, `hour_of_day`, `pin_code_freq`, `ifsc_freq`) to confirm none acts as a trivial shortcut.

## Configuration summary (`configs/submission_config.json`, seed 42)
- 5,000 applications: 4,713 honest and 287 in rings (5.74%), over 89 days from 2026-09-01.
- 13 rings in 5 attack families:
  - `shared_payout_account`: R01-R03 (69 members)
  - `device_sim_farm`: R04-R06, R12 (67)
  - `temporal_coordinated_burst`: R07, R08 (54)
  - `multi_relational_aml_inspired`: R09, R10 (55)
  - `identity_camouflage`: R11, R13 (42)
