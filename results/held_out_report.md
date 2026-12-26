# PS-02 Held-Out Evaluation & Generalization Report (V5)

## 0. Headline (read this first)

The number we trust most is the **blind** score: three datasets from `scripts/blind_generator.py`, a generator written
*after* the V5 rules were frozen and scored once, with different name pools, PIN codes, ring designs and benign traps
aimed at our own rules.

| Detector | Blind mean score (3 seeds) |
| :--- | ---: |
| Starter-Kit Baseline | 50.4 |
| V4 (previous) | 79.0 |
| **V5 (run.py)** | **87.0** |

Scores on our own generator are higher than this and should be read as an optimistic upper bound.

## 1. Leave-One-Attack-Family-Out (LOAO) Per-Family Results

The shipped `run.py` detector is **unsupervised**: it has no trained weights, so "train on all but one family" does not
apply to it directly. Its column below is simply its recall on each family. The rule thresholds were set by hand while
looking at our own generator, so this table is not a blind test of the shipped detector; section 2 is.
To answer the brief's held-out question literally, we also trained RandomForest and HistGradientBoosting models on honest
rows plus four families and tested on the fifth. Those supervised models are reported for comparison only; they are not shipped.

| held_out_family               |   n_members |   n_rings |   v5_unsupervised_rec_2fpr |   rf_loao_rec_2fpr |   hgb_loao_rec_2fpr |   hybrid_loao_rec_2fpr |   v5_ring_recall | rings_matched   |
|:------------------------------|------------:|----------:|---------------------------:|-------------------:|--------------------:|-----------------------:|-----------------:|:----------------|
| device_sim_farm               |          52 |         3 |                          1 |                  1 |                   1 |                      1 |           0.6667 | 2/3             |
| identity_camouflage           |          30 |         1 |                          1 |                  1 |                   1 |                      1 |           1      | 1/1             |
| multi_relational_aml_inspired |          55 |         2 |                          1 |                  1 |                   1 |                      1 |           1      | 2/2             |
| shared_payout_account         |          69 |         3 |                          1 |                  1 |                   1 |                      1 |           1      | 3/3             |
| temporal_coordinated_burst    |          54 |         2 |                          1 |                  1 |                   1 |                      1 |           1      | 2/2             |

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

| dataset                                | independence   | detector             |   recall_at_2fpr |   ring_precision |   ring_recall |   matched_rings |   predicted_rings |   true_rings |   total_score |
|:---------------------------------------|:---------------|:---------------------|-----------------:|-----------------:|--------------:|----------------:|------------------:|-------------:|--------------:|
| Main Generator (5,000 rows)            | own            | Starter-Kit Baseline |           0.7231 |           0.0735 |        0.4545 |               5 |                68 |           11 |         49.36 |
| Main Generator (5,000 rows)            | own            | V4 (previous)        |           1      |           0.5    |        0.9091 |              10 |                20 |           11 |         85.23 |
| Main Generator (5,000 rows)            | own            | V5 (run.py)          |           1      |           0.7143 |        0.9091 |              10 |                14 |           11 |         90.58 |
| Alt Generator (2,500 rows)             | own            | Starter-Kit Baseline |           0.7391 |           0.375  |        0.75   |               3 |                 8 |            4 |         65.08 |
| Alt Generator (2,500 rows)             | own            | V4 (previous)        |           1      |           1      |        1      |               4 |                 4 |            4 |        100    |
| Alt Generator (2,500 rows)             | own            | V5 (run.py)          |           1      |           1      |        1      |               4 |                 4 |            4 |        100    |
| Organiser Sample (200 rows)            | organiser      | Starter-Kit Baseline |           1      |           1      |        1      |               3 |                 3 |            3 |        100    |
| Organiser Sample (200 rows)            | organiser      | V4 (previous)        |           1      |           1      |        0.6667 |               2 |                 2 |            3 |         91.67 |
| Organiser Sample (200 rows)            | organiser      | V5 (run.py)          |           1      |           1      |        1      |               3 |                 3 |            3 |        100    |
| Notebook Generator (5,000 rows)        | diagnosis      | Starter-Kit Baseline |           0.1278 |           0.0079 |        0.1429 |               1 |               127 |            7 |         10.16 |
| Notebook Generator (5,000 rows)        | diagnosis      | V4 (previous)        |           1      |           0.3    |        0.8571 |               6 |                20 |            7 |         78.93 |
| Notebook Generator (5,000 rows)        | diagnosis      | V5 (run.py)          |           1      |           0.7778 |        1      |               7 |                 9 |            7 |         94.44 |
| Blind Generator seed 9001 (5,000 rows) | blind          | Starter-Kit Baseline |           0.5725 |           0.1176 |        0.7143 |              10 |                85 |           14 |         49.42 |
| Blind Generator seed 9001 (5,000 rows) | blind          | V4 (previous)        |           0.9302 |           0.2593 |        1      |              14 |                54 |           14 |         77.99 |
| Blind Generator seed 9001 (5,000 rows) | blind          | V5 (run.py)          |           1      |           0.4667 |        1      |              14 |                30 |           14 |         86.67 |
| Blind Generator seed 9002 (5,000 rows) | blind          | Starter-Kit Baseline |           0.6169 |           0.1316 |        0.7143 |              10 |                76 |           14 |         51.99 |
| Blind Generator seed 9002 (5,000 rows) | blind          | V4 (previous)        |           0.9704 |           0.3043 |        1      |              14 |                46 |           14 |         81.13 |
| Blind Generator seed 9002 (5,000 rows) | blind          | V5 (run.py)          |           0.9926 |           0.4828 |        1      |              14 |                29 |           14 |         86.7  |
| Blind Generator seed 9003 (5,000 rows) | blind          | Starter-Kit Baseline |           0.5731 |           0.1266 |        0.7143 |              10 |                79 |           14 |         49.68 |
| Blind Generator seed 9003 (5,000 rows) | blind          | V4 (previous)        |           0.9076 |           0.2979 |        1      |              14 |                47 |           14 |         77.82 |
| Blind Generator seed 9003 (5,000 rows) | blind          | V5 (run.py)          |           1      |           0.5    |        1      |              14 |                28 |           14 |         87.5  |

## 3. Multi-Seed Robustness (5 Seeds, Mean +/- 95% CI)

- **Total Score:** `94.28 +/- 3.62` / 100
- **Recall @ 2% FPR:** `0.9977 +/- 0.0030`
- **Ring Precision:** `0.8121 +/- 0.1016`
- **Ring Recall:** `0.9636 +/- 0.0436`

## 4. Latency Budget & Pre-Disbursal Incremental Benchmark

- **Stated Latency Budget:** `< 15 ms` P99 per application (pre-disbursal real-time stream); `< 2.0 s` batch for 5,000 applications.
- **Measured Batch (`run.py`, 5,000 rows):** `0.084 s`
- **Measured Incremental (`IncrementalFraudScorer`, 5,000 apps in chronological order):**
  - Mean: `0.0082 ms` | P95: `0.0159 ms` | P99: `0.0474 ms` | Max: `0.5045 ms` | Within Budget: `True`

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
