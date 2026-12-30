# From V5 to V6: what changed and what it did

V5 is frozen in `src/detector_v5_baseline.py` and `src/graph_builder_v5_baseline.py` for comparison and rollback.

## Why V5 reported too many rings

On our generator, almost all false rings were pieces of real rings. On the second generator, they were honest people
using one web kiosk. Stricter thresholds would have fixed neither.

## Changes

| Change | Where | Affects |
| :--- | :--- | :--- |
| Link one identity re-used from different PINs (3+ applications) | `graph_builder.py` | scores and rings |
| Link a burst of 5+ applications to one bank branch, judged against that branch's own rate | `graph_builder.py` | scores and rings |
| Treat 3+ groups of strangers sharing phones, SIMs or accounts in one PIN within days as one operation | `detector.py` | scores and rings |
| Leave web kiosks, one-surname family phones and reissued SIMs out of the ring list | `ring_refiner.py` | rings only |
| Report small related groups as one ring | `ring_refiner.py` | rings only |
| Keep letters of any script in names | `entity_resolution.py` | non-Latin names only |

## Result on 14 datasets first scored after the rules were frozen

| Mean | V5, our generator (8 seeds) | V6 | V5, second generator (4 seeds) | V6 |
| :--- | ---: | ---: | ---: | ---: |
| Recall at 2% false-positive rate | 0.996 | 1.000 | 0.996 | 0.996 |
| Ring precision | 0.649 | 0.901 | 0.471 | 0.891 |
| Ring recall | 0.886 | 0.977 | 1.000 | 1.000 |
| Score | 88.2 | 97.0 | 86.6 | 97.1 |

Two seeds of a third generator scored 100 before and after. V6 was never worse than V5 on any of the 14. These are new
seeds, not new generators. On our generator most of the gain comes from linking identities across PINs. The branch-burst
and phone-pool rules changed nothing on the seven datasets where we switched them off one at a time; their only evidence
is our stress test and our own test set.

## Tried and left off (mean of 11 development datasets; the submitted policy gives 0.948 precision, 1.000 recall)

Each row is that rule alone, against 0.765 precision and 0.983 recall with every ring rule off.

| Rule | Ring precision | Ring recall |
| :--- | ---: | ---: |
| Split weak bridges | 0.710 | 0.959 |
| Corroborate look-alike identities | 0.765 | 0.983 |
| Require 2 evidence signals | 0.784 | 0.983 |
| Require 3 evidence signals | 0.848 | 0.862 |

Reproduce: `scripts/compare_detectors.py --set final`, `scripts/ablate_ring_rules.py`, `scripts/stress_tests.py`.
Limitations are in `results/held_out_report.md`, sections 1 and 3.
