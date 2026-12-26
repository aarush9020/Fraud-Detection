# PS-02 Demo Video Script (4 minutes)

- **0:00-0:40 Problem and compliance:** Instant Indian digital lending must stop coordinated rings without touching contacts, call logs or SMS (RBI Digital Lending Directions, Google Play policy). The payout account is what a ring must reuse.
- **0:40-1:30 Generator:** Show `generation_report.txt`: 21/21 checks; a non-graph classifier gets AUC 0.59; the naive shared-ID rule pays 13.5% FPR. Show the five attack families and the honest decoys (family phones, kiosks, joint accounts).
- **1:30-2:30 Detector live:** Run `python run.py --input testcases/applications.csv --output scores.csv` (~0.1 s). Explain the three V5 timing rules in one line each, using the organiser-sample ring (three strangers, one phone, 22 minutes) as the example V4 missed.
- **2:30-3:15 Honest held-out:** Open `results/held_out_report.md`. Lead with the blind number (V5 87.0 vs V4 79.0 vs baseline 50.4, scored once on a generator written after V5 was frozen). Then say what we miss: kiosk morning bursts, a split 9-member SIM ring, zero-identifier members.
- **3:15-3:50 Ring view:** Open `ring_view.html`, click one payout-funnel ring and one burst ring, and read the verdict sentence and top reasons aloud.
- **3:50-4:00 Wrap-up:** Training-free and explainable; every ring comes with the shared entities and timing that justify holding disbursal.
