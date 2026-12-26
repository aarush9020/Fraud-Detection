# PS-02 Assumptions & Public Sources

1. **Direct Bank Disbursal & Compliant Data Collection**
   - *Assumption:* Every loan is disbursed directly into a borrower bank account (`payout_account_hash`, `ifsc`) with zero access to contacts, call logs, SMS, or precise location.
   - *Source:* Reserve Bank of India (Digital Lending) Directions, 2025 (https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=12848) and Google Play Personal Loans Policy for India (https://support.google.com/googleplay/android-developer/answer/9876821).
   - *Identifier Provenance (Assumption, not fact):* Because Google Play restricts reading phone numbers directly, `sim_hash` is assumed to be a server-side SHA-256 hash of an OTP-verified mobile number, and `device_id` is an app-scoped installation/device fingerprint.

2. **Fraud Base Rate (5.20%)**
   - *Assumption:* Set to `5.20%` (`260 / 5,000`) to satisfy the competition's required `2%-10%` band.
   - *Honest Caveat:* Public RBI bank-fraud statistics cover frauds of Rs. 1 lakh and above and therefore cannot empirically validate a small-ticket (`Rs. 1,000-50,000`) digital-lending fraud base rate.

3. **Indian Digital Payment Rhythm & Ticket Distribution**
   - *Assumption:* 24-hour IST diurnal curve with payday/bill-cycle lift (days 1-6) and mixed-rounded small-ticket amounts (`Rs. 1,000-50,000`).
   - *Source:* NPCI UPI Product Statistics (https://www.npci.org.in/product/upi/product-statistics) and PaySim multi-agent simulation methodology (Lopez-Rojas et al., EMSS 2016, https://www.msc-les.org/proceedings/emss/2016/EMSS2016_249.pdf).

4. **Benign Sharing & Low-Degree Chains**
   - *Assumption:* Honest payout accounts and SIMs are rarely shared (degree <= 3, reflecting RBI direct-disbursal rules), while shared family phones and single-PIN assisted-service web kiosks occur legitimately. Fraud rings keep most payout/SIM degrees <= 3 via chains and cycles (inspired by IBM AMLSim, https://github.com/IBM/AMLSim).

5. **Methodological Positioning**
   - Our detector uses FRAUDAR-style column-weighted peeling (`1/log(deg+c)`), Louvain community detection with a connected-component refinement pass (Leiden's connectivity guarantee; `leidenalg` is used only if installed), Fellegi-Sunter TF-adjusted record linkage, and hub/camouflage filters *inspired by* (not neural implementations of) CARE-GNN, HoloScope, and GraphConsis.

6. **V5 timing assumptions (detector, not generator)**
   - *Assumption:* An honest household shares a phone but applies over hours or days, each member with their own SIM; a coordinated ring files several identities from one handset within hours, often across PIN codes or operating systems.
   - *Honest caveat:* These thresholds (3-hour burst, 2-hour median household gap, 72-hour repeat-borrower gap) are judgement calls, not public statistics. We found no public Indian data on household phone sharing in loan applications. Honest assisted-service kiosks that file several loans in one morning break the burst assumption; see `results/held_out_report.md`.
