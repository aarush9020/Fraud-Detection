# Team name · PS-02 One Person, Many Phones

Team ID: TB-___   <!-- fill in before submitting -->

## How to run

```bash
pip install -r requirements.txt
python run.py --input applications.csv --output scores.csv
```

`run.py` reads only the 11 official `applications.csv` columns. It never reads `labels.csv` or audit metadata.
Output has one row per application: `application_id,fraud_score,ring_id`. A 5,000-row file takes about 0.1-0.3 s on a laptop CPU.

Other entry points:

```bash
python generate.py --config configs/default_config.json --out .            # regenerate testcases/ (byte-identical, seed 42)
python evaluate.py --applications testcases/applications.csv --labels testcases/labels.csv --scores scores.csv
pip install -r requirements-dev.txt && python evaluate_all.py              # refresh everything in results/
python scripts/build_ring_view.py --input testcases/applications.csv --output ring_view.html
python -m pytest -q tests
```

## What we built

**Generator.** `src/` builds 5,000 synthetic Tier 2-4 applications over 89 days with Indian-shaped fields. It uses only
data a compliant lending app may collect. Eleven rings across five attack families are embedded inside honest traffic
that deliberately shares identifiers: family phones, kiosks, joint accounts, SIM recycling and repeat borrowers. This
means naive "shared identifier = fraud" rules have a real false-positive cost (13.5% FPR for degree >= 2). Every
assumption and its public source is in `assumptions.md`; 21 leakage and schema checks are in `generation_report.txt`.

**Entity resolution.** Two devices, SIMs or accounts are "the same" only on exact hash match. Two *people* are linked
by a Fellegi-Sunter score on name (typo-tolerant, surname-frequency weighted), DOB proximity and PIN. Full rules are in
`docs/entity_resolution.md`.

**Detector (V5, `src/detector.py`).**
1. Build an application graph from shared device / SIM / payout identifiers plus fuzzy identity links, after suppressing
   benign hubs (kiosks, same-person repeat loans, recycled SIMs).
2. Score density with FRAUDAR-style weighted peeling (rare shared entities weigh more).
3. Split large components with Louvain community detection plus a connected-component refinement pass, so every
   predicted ring is internally connected. (`leidenalg` is used instead if installed; it is not required.)
4. **V5 timing rules** on each candidate cluster:
   - *Burst*: 3-12 linked applications inside 3 hours, plus a sign that one handset serves several people (several PINs,
     Android and iOS on one device ID, or at least 4 applications). The cluster becomes a ring.
   - *Household*: up to 5 people with one surname and one PIN, each with their own SIM, applying hours or days apart, with
     no same-person clones closer than 72 h. The cluster is treated as benign.
   - *Merge*: fragmented pods with the same PIN merge only if their activity windows sit within 6 h of each other, or
     within 72 h when they also share an IFSC.
5. The application score blends cluster confidence with local evidence. Every ring gets plain-language reasons for the
   analyst ring view.

**Ring view.** `ring_view.html` is a single offline page: the ring list, a one-sentence verdict, a shared-entity graph,
a timeline and the top reasons.

## Results (honest summary; details in `results/held_out_report.md`)

| Dataset | Independence | Baseline | V4 (previous) | V5 (shipped) |
| :--- | :--- | ---: | ---: | ---: |
| Our main generator, seed 42 | own | 49.4 | 85.2 | 90.6 |
| Organiser 200-row sample | organiser | 100.0 | 91.7 | 100.0 |
| Notebook generator, 5,000 rows | used to design V5 | 10.2 | 78.9 | 94.4 |
| Blind generator, 3 seeds (mean) | blind | 50.4 | 79.0 | 87.0 |

The blind generator (`scripts/blind_generator.py`) was written after V5 was frozen and was scored once. It is the number
we trust most. The main remaining weakness is honest assisted-service kiosks filing several loans in one morning: V5
flags them as rings, which caps blind ring precision near 0.5.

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

`run.py` (entry point) · `src/` (generator, entity resolution, detector; `detector_v4.py` is a frozen copy kept for comparison) ·
`testcases/` (our 5,000-row test set) · `testcases_sample/` (organiser sample) · `testcases_external/` (notebook-generator dataset) ·
`scripts/` (ring view builder, blind generator, packaging check) · `results/` (per-family table, cross-generator matrix,
multi-seed CI, held-out report) · `docs/` (entity resolution spec, research notes, demo script) · `tests/` (15 unit tests).

## Limitation

This is an explainable graph detector tested on synthetic data. The scores above are not evidence of real-world accuracy.
