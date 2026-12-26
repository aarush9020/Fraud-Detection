# PS-02 Summary

We generate 5,000 deterministic synthetic loan applications with 11 fraud rings across five declared attack families.
The honest traffic deliberately shares devices, SIMs and accounts (family phones, kiosks, joint accounts, SIM recycling,
repeat borrowers), so "shared identifier = fraud" costs 13.5% false positives. Inference uses only `applications.csv`;
labels are reserved for evaluation.

The V5 detector links applications that share a device, SIM or payout account, or that look like the same person by
Fellegi-Sunter name + DOB matching. It suppresses benign hubs and weights rare shared entities more heavily. Large
components are split with Louvain plus connected-component refinement. Each candidate cluster then passes three timing
rules: a tight multi-person burst on one handset becomes a ring; a one-surname household applying over days is benign;
fragments merge only if their windows touch or they share an IFSC. The entry point is
`python run.py --input applications.csv --output scores.csv` (CPU only, no pretrained model, about 0.1-0.3 s for 5,000 rows).

| Dataset | V4 (previous) | V5 (shipped) |
| :--- | ---: | ---: |
| Our main generator (seed 42) | 85.2 | 90.6 |
| Our main generator, 5 seeds (mean) | 87.8 | 94.3 |
| Organiser sample | 91.7 | 100.0 |
| Notebook generator (used to design V5, not blind) | 78.9 | 94.4 |
| **Blind generator, 3 seeds (written after V5 was frozen)** | **79.0** | **87.0** |

What we still miss: honest kiosk operators filing several loans in one morning get flagged as rings (about 14 false rings
per 5,000 rows on the blind sets). A 9-member low-degree SIM ring on our own data splits into 3-member pods. Ring members
that share no identifier and use an unrelated name cannot be linked. Full details are in `results/held_out_report.md`.
None of these scores is evidence of real-world accuracy.
