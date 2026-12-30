# PS-02 held-out evaluation report (V6, the submitted detector)

Regenerate with `python evaluate_all.py`. Every number below comes from that run unless it says otherwise.

## 1. What to trust

| Detector | Our test set | Our generator, 8 fresh seeds | Second generator, 4 fresh seeds | Organiser sample | Notebook generator |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Starter-kit baseline | 44.9 | 50.3 | 55.0 | 100.0 | 10.2 |
| V4 | 70.6 | 84.8 | 79.0 | 91.7 | 78.9 |
| V5 | 71.0 | 88.2 | 86.6 | 100.0 | 94.4 |
| V6 (run.py) | 93.7 | 97.0 | 97.1 | 100.0 | 94.4 |

**V6 has no untouched outside test.** The second generator (`scripts/blind_generator.py`) was written after V5 was frozen
and scored once: V5 got 87.0, and that is our only truly blind number. Its kiosk false alarms then led to V6's kiosk
rule, so V6's score on new seeds of that generator is optimistic. The notebook set was used to design V5 and V6 gained
nothing on it. Expect lower scores on other teams' data.

## 2. Leave one attack family out

The submitted detector is a set of rules with no trained weights, so there is nothing to retrain per family; its columns
are its recall on each family. To follow the brief literally we also trained RandomForest (RF) and gradient-boosting
(HGB) models on honest rows plus all other families and tested them on the held-out one. They are not submitted.

| held_out_family               |   n_members |   n_rings |   v6_rec_2fpr |   rf_rec_2fpr |   hgb_rec_2fpr |   v6_rf_blend_rec_2fpr |   v6_ring_recall | rings_matched   |
|:------------------------------|------------:|----------:|--------------:|--------------:|---------------:|-----------------------:|-----------------:|:----------------|
| device_sim_farm               |          67 |         4 |        0.8657 |             1 |         0.8955 |                 0.8657 |                1 | 4/4             |
| identity_camouflage           |          42 |         2 |        1      |             1 |         1      |                 1      |                1 | 2/2             |
| multi_relational_aml_inspired |          55 |         2 |        1      |             1 |         1      |                 1      |                1 | 2/2             |
| shared_payout_account         |          69 |         3 |        1      |             1 |         1      |                 1      |                1 | 3/3             |
| temporal_coordinated_burst    |          54 |         2 |        1      |             1 |         1      |                 1      |                1 | 2/2             |

The rules were written by people who know these families, so the V6 columns are not a blind test.

## 3. Patterns no generator here produces (`python scripts/stress_tests.py`)

Ten rings or honest groups each. The tests were written by us, some alongside the rule they test.

- **Found:** SIM/payout chains, rotating phone pools, slow use of one account, bursts at one bank branch, and one
  identity re-used from changing PINs (10 of 10 each).
- **Missed:** a daytime fraud farm on one web device in one PIN (0 of 10). It looks exactly like an honest kiosk session.
  V5 caught it, at the price of flagging every honest session. Its applications still get high scores.
- **Honest groups wrongly called rings:** an agent filing loans from one Android phone (10 of 10). Families, web kiosks
  and reissued SIMs: 0 of 10.
- **Hidden identifiers:** hiding a quarter of the identifiers used by fraud drops the mean score from 96.2 to 80.8;
  hiding half drops it to 75.1 (V5: 91.0, 69.5, 59.8).

## 4. Full matrix

| dataset          | relation   | detector             |   recall_at_2fpr |   ring_precision |   ring_recall |   matched_rings |   predicted_rings |   true_rings |   total_score |
|:-----------------|:-----------|:---------------------|-----------------:|-----------------:|--------------:|----------------:|------------------:|-------------:|--------------:|
| testcases        | own        | Starter-kit baseline |           0.6368 |           0.0625 |        0.4615 |               6 |                96 |           13 |         44.94 |
| testcases        | own        | V4                   |           0.9233 |           0.2083 |        0.7692 |              10 |                48 |           13 |         70.61 |
| testcases        | own        | V5                   |           0.9233 |           0.2222 |        0.7692 |              10 |                45 |           13 |         70.95 |
| testcases        | own        | V6 (run.py)          |           0.9686 |           0.8125 |        1      |              13 |                16 |           13 |         93.74 |
| main-42          | own        | Starter-kit baseline |           0.7231 |           0.0735 |        0.4545 |               5 |                68 |           11 |         49.36 |
| main-42          | own        | V4                   |           1      |           0.5    |        0.9091 |              10 |                20 |           11 |         85.23 |
| main-42          | own        | V5                   |           1      |           0.7143 |        0.9091 |              10 |                14 |           11 |         90.58 |
| main-42          | own        | V6 (run.py)          |           1      |           0.8462 |        1      |              11 |                13 |           11 |         96.15 |
| alt-777          | own        | Starter-kit baseline |           0.7391 |           0.375  |        0.75   |               3 |                 8 |            4 |         65.08 |
| alt-777          | own        | V4                   |           1      |           1      |        1      |               4 |                 4 |            4 |        100    |
| alt-777          | own        | V5                   |           1      |           1      |        1      |               4 |                 4 |            4 |        100    |
| alt-777          | own        | V6 (run.py)          |           1      |           1      |        1      |               4 |                 4 |            4 |        100    |
| organiser-sample | organiser  | Starter-kit baseline |           1      |           1      |        1      |               3 |                 3 |            3 |        100    |
| organiser-sample | organiser  | V4                   |           1      |           1      |        0.6667 |               2 |                 2 |            3 |         91.67 |
| organiser-sample | organiser  | V5                   |           1      |           1      |        1      |               3 |                 3 |            3 |        100    |
| organiser-sample | organiser  | V6 (run.py)          |           1      |           1      |        1      |               3 |                 3 |            3 |        100    |
| notebook         | diagnosis  | Starter-kit baseline |           0.1278 |           0.0079 |        0.1429 |               1 |               127 |            7 |         10.16 |
| notebook         | diagnosis  | V4                   |           1      |           0.3    |        0.8571 |               6 |                20 |            7 |         78.93 |
| notebook         | diagnosis  | V5                   |           1      |           0.7778 |        1      |               7 |                 9 |            7 |         94.44 |
| notebook         | diagnosis  | V6 (run.py)          |           1      |           0.7778 |        1      |               7 |                 9 |            7 |         94.44 |
| blind-6001       | informed   | Starter-kit baseline |           0.5789 |           0.1341 |        0.7857 |              11 |                82 |           14 |         51.94 |
| blind-6001       | informed   | V4                   |           0.9643 |           0.28   |        1      |              14 |                50 |           14 |         80.21 |
| blind-6001       | informed   | V5                   |           0.9911 |           0.4516 |        1      |              14 |                31 |           14 |         85.84 |
| blind-6001       | informed   | V6 (run.py)          |           0.9911 |           0.8235 |        1      |              14 |                17 |           14 |         95.14 |
| blind-6002       | informed   | Starter-kit baseline |           0.6006 |           0.1233 |        0.6429 |               9 |                73 |           14 |         49.18 |
| blind-6002       | informed   | V4                   |           0.9542 |           0.2857 |        1      |              14 |                49 |           14 |         79.85 |
| blind-6002       | informed   | V5                   |           1      |           0.4828 |        1      |              14 |                29 |           14 |         87.07 |
| blind-6002       | informed   | V6 (run.py)          |           1      |           0.9333 |        1      |              14 |                15 |           14 |         98.33 |
| blind-6003       | informed   | Starter-kit baseline |           0.7328 |           0.1375 |        0.7857 |              11 |                80 |           14 |         59.72 |
| blind-6003       | informed   | V4                   |           0.916  |           0.2642 |        1      |              14 |                53 |           14 |         77.41 |
| blind-6003       | informed   | V5                   |           0.9924 |           0.4667 |        1      |              14 |                30 |           14 |         86.28 |
| blind-6003       | informed   | V6 (run.py)          |           0.9924 |           0.875  |        1      |              14 |                16 |           14 |         96.49 |
| blind-6004       | informed   | Starter-kit baseline |           0.7216 |           0.1375 |        0.7857 |              11 |                80 |           14 |         59.16 |
| blind-6004       | informed   | V4                   |           0.9231 |           0.2917 |        1      |              14 |                48 |           14 |         78.45 |
| blind-6004       | informed   | V5                   |           1      |           0.4828 |        1      |              14 |                29 |           14 |         87.07 |
| blind-6004       | informed   | V6 (run.py)          |           1      |           0.9333 |        1      |              14 |                15 |           14 |         98.33 |

## 5. Our generator across seeds 5001-5008 (V6, mean and 95% interval)

- Score: 97.0 +/- 2.7
- Recall at 2% false-positive rate: 1.000 +/- 0.000
- Ring precision: 0.901 +/- 0.087
- Ring recall: 0.977 +/- 0.029

## 6. Latency

Budget: under 2 s for a 5,000-row batch and under 15 ms (99th percentile) per application in streaming mode.

- Batch scoring: 0.23 s (measured on our laptop, excluding Python start-up)
- Streaming (`IncrementalFraudScorer`): mean 0.0127 ms, 99th percentile 0.0511 ms

The streaming scorer is a simpler method that sees past applications only. On our test set its recall at a 2%
false-positive rate is 0.424, against 0.969 for the batch detector, which can see the whole file.

## 7. Thresholds and where they came from

| Rule | Value | Basis |
| :--- | :--- | :--- |
| Entity weight | `alpha / log(degree + 5)`; payout 3.0, SIM 2.0, device 1.6 | FRAUDAR damping; ordering is our judgement |
| Same-person link | Fellegi-Sunter probability >= 0.72 in one PIN; near-identical name and birth date (<= 3 days) within 14 days across PINs, groups of 3+ | Judgement |
| Burst | 3-12 linked applications in 3 h, plus several PINs, Android and iOS, or 4+ applications | Organiser sample |
| Branch burst | 5+ applications to one IFSC in 3 h, Poisson p <= 1e-6 against that branch's own rate | Statistical, not tuned |
| Phone pool | 3+ groups of strangers, each sharing one identifier, one PIN, gaps <= 48 h | Stress test |
| Web kiosk | One web device, one PIN, own SIM and account each, one daytime session or spread over 12+ days: not a ring | Second generator |
| Family phone | One surname, one PIN, own SIM and account, no look-alike identities: not a ring | Notebook generator, stress test |
| Reissued SIM | 3-4 strangers, 20+ days between uses, nothing else shared: not a ring | Stress test |

All data is synthetic. None of this is evidence of real-world accuracy.
