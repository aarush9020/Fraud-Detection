# Team name · PS-02 One Person, Many Phones

Team ID: TB-___   <!-- fill in before submitting -->

## How to run

```bash
pip install -r requirements.txt
python run.py --input applications.csv --output scores.csv
```

`run.py` reads only the 11 official `applications.csv` columns. It never reads `labels.csv` or audit metadata.
Output has one row per application: `application_id,fraud_score,ring_id`. A 5,000-row file takes about 1-2 s on a laptop CPU, including start-up.

Other entry points:

```bash
python generate.py --config configs/submission_config.json --output-dir .  # regenerate testcases/ (byte-identical, seed 42)
python evaluate.py --applications testcases/applications.csv --labels testcases/labels.csv --scores scores.csv
pip install -r requirements-dev.txt && python evaluate_all.py              # refresh everything in results/
python scripts/build_ring_view.py --input testcases/applications.csv --output ring_view.html
python -m pytest -q tests
```

## What we built

**Generator.** `src/` builds 5,000 synthetic Tier 2-4 applications over 89 days with Indian-shaped fields. It uses only
data a compliant lending app may collect. Thirteen rings across five attack families are embedded inside honest
traffic that deliberately shares identifiers: family phones, kiosks, joint accounts, reissued SIMs and repeat borrowers.
A naive "shared identifier = fraud" rule would wrongly flag 16.0% of honest applicants. Every
assumption and its public source is in `assumptions.md`; 21 leakage and schema checks are in `generation_report.txt`.

**Entity resolution.** Two devices, SIMs or accounts are "the same" only on exact hash match. Two *people* are linked
by a Fellegi-Sunter score on name (typo-tolerant, surname-frequency weighted), DOB proximity and PIN, or by a
near-identical name and birth date re-used 3 or more times across PINs. Full rules are in
`docs/entity_resolution.md`.

**Detector (V6, `src/detector.py`).**
1. Build a graph of applications that share a device, SIM or payout account, that re-use a near-identical name and birth
   date (also across PIN codes), or that hit one bank branch far faster than its usual rate. Known harmless hubs are
   skipped: spread-out kiosks, repeat borrowers and SIMs with two users far apart.
2. Score density with FRAUDAR-style weighted peeling, so rare shared items count for more.
3. Split large components with Louvain plus a connected-component pass. (`leidenalg` is used if installed; not required.)
4. Join look-alike groups: small groups of strangers sharing phones in one PIN within days are one rotating phone pool.
5. Apply timing rules: a tight burst of different people on one handset is a ring; one surname applying over days is a
   household.
6. Blend group confidence with local evidence into `fraud_score`.
7. Decide ring membership (`src/ring_refiner.py`), which never changes `fraud_score`: web-kiosk sessions, family phones
   and reissued numbers are not listed as rings, and pieces of one operation are reported together.

**Ring view.** `ring_view.html` is one offline page. Each group opens with a sentence saying why it is suspicious, then
a picture of what is shared, when they applied, and what to check first.

## Results (details and limits in `results/held_out_report.md`)

| Score out of 100 | How independent is it? | Starter baseline | V5 | V6 (submitted) |
| :--- | :--- | ---: | ---: | ---: |
| Our test set (`testcases/`) | ours | 44.9 | 71.0 | 93.7 |
| Our generator, 8 new seeds | ours | 50.3 | 88.2 | 97.0 |
| Second generator, 4 new seeds | informed one rule | 55.0 | 86.6 | 97.1 |
| Organiser sample, 200 rows | organiser | 100.0 | 100.0 | 100.0 |
| Notebook generator | used to design V5 | 10.2 | 94.4 | 94.4 |

V6 has not been tested on a generator we had no contact with. Our only truly blind result is V5's 87.0 on the second
generator before we studied it. Expect lower scores on other teams' data.

## Data, models and tools used

| Item | Use | Link | Licence |
| :--- | :--- | :--- | :--- |
| PaySim (Lopez-Rojas et al.) | Method only: agent-based background traffic. No data copied. | https://www.kaggle.com/datasets/ealaxi/paysim1 | As stated on the Kaggle page (check before submitting) |
| IBM AMLSim | Method only: ring motifs (fan-in, cycles, scatter-gather). No code copied. | https://github.com/IBM/AMLSim | Apache-2.0 |
| Sparkov generator | Method only: per-profile amount and time distributions. No code copied. | https://github.com/namebrandon/Sparkov_Data_Generation | No licence stated in the repository |
| Elliptic dataset | Method reading only, for graph features. No data used. | https://www.kaggle.com/datasets/ellipticco/elliptic-data-set | As stated on the Kaggle page (check before submitting) |
| FRAUDAR (Hooi et al., KDD 2016) | Weighted dense-block peeling idea | https://bhooi.github.io/papers/fraudar_kdd16.pdf | Paper (cited, no code used) |
| Fellegi-Sunter / Splink docs | Record-linkage scoring idea | https://github.com/moj-analytical-services/splink | MIT |
| RBI Digital Lending Directions; Google Play personal-loan policy | What data an app may collect; direct disbursal | see `assumptions.md` | Public documents |
| numpy, pandas, scipy, networkx | Runtime | PyPI | BSD-3 / BSD-3 / BSD-3 / BSD-3 |
| scikit-learn, tabulate | Offline evaluation only (`evaluate_all.py`) | PyPI | BSD-3 / MIT |
| Pretrained models | None | - | - |
| AI assistants | <!-- list every AI tool the team used (e.g. Claude, ChatGPT, Copilot) and for what --> | | |

No personal or customer data is used anywhere. All names, IDs and hashes are synthetic.

## Repository map

`run.py` (entry point) · `src/` (generator, entity resolution, detector; `detector_v4.py` and the `*_v5_baseline.py`
files are frozen copies for comparison) · `configs/` (`submission_config.json` builds `testcases/`; `default_config.json`
is the earlier, easier set) · `testcases/` (our 5,000-row test set) · `testcases_sample/` (organiser sample) ·
`testcases_external/` (notebook-generator dataset) · `scripts/` (ring view, comparisons, stress tests, second generator) ·
`results/` (held-out report, per-family table, matrix, V5-to-V6 report) · `docs/` (entity resolution, research notes, demo
script) · `tests/` (35 unit tests).

## Limitation

This is an explainable graph detector tested on synthetic data. The scores above are not evidence of real-world accuracy.
