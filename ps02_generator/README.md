# PS-02 · One Person, Many Phones

This repository contains a deterministic synthetic loan-application generator and a graph-based PS-02 fraud-detection baseline.

## Install

```bash
python -m pip install -r requirements.txt
```

## Generate the synthetic dataset

From this directory:

```bash
python generate.py --config configs/default_config.json --out .
```

## Run the detector

```bash
python run.py --input testcases/applications.csv --output scores.csv
```

The detector reads only the 11 official `applications.csv` columns. It does not read `labels.csv` or audit metadata. Output contains one row per application with `application_id,fraud_score,ring_id`.

## Approach

The detector builds a multi-relational application graph from shared device, SIM, and payout identifiers. Rare shared entities and agreement across entity types receive more weight. Connected components propose candidate rings, and component size supplies a simple application-level risk score. Shared-entity edges are weighted by rarity and cross-entity agreement for future model calibration.

## Important limitation

This is an explainable graph baseline, not a production lending decision system. The synthetic benchmark is not evidence of real-world accuracy. Evaluate it with the official checker and held-out synthetic attack patterns before making claims about performance.
