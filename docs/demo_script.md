# PS-02 demo video script (about 4 minutes)

- **0:00-0:30 Problem.** One person can apply fifty times with small changes. Looked at one at a time, each application is
  fine; the link between them is not. We use only data a compliant lending app may collect: no contacts, call logs or SMS.
- **0:30-1:20 Our test set.** Open `testcases/README.md`, then `generation_report.txt` (21 of 21 checks). Show two rings:
  one person applying 12 times from new PINs, and five phones passed between 15 applicants. Then show the honest
  look-alikes: a kiosk agent, a family sharing a phone, a reissued number. Flagging every shared identifier would wrongly
  flag 16% of honest applicants.
- **1:20-2:10 Detector live.** Run `python run.py --input testcases/applications.csv --output scores.csv`, then
  `evaluate.py`: 93.7, against 44.9 for the starter baseline.
- **2:10-3:00 Ring view.** Open `ring_view.html`. Read one headline aloud ("6 of these 20 loans would be paid into the
  same bank account"), point at the picture, then "Check this first". Open one re-used-identity ring as well.
- **3:00-3:50 What we got wrong.** Open `results/held_out_report.md`. Say plainly: our only blind test gave an earlier
  version 87.0, and we have since used that generator to improve, so newer scores on it are optimistic. A fraud farm that
  looks exactly like a web kiosk is not grouped. Agents using one Android phone are wrongly flagged. The streaming scorer
  is much weaker than the batch detector.
- **3:50-4:00 Close.** Every flagged group comes with a reason and a next check a person can act on.
