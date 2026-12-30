# PS-02 Synthetic Test Set

5000 synthetic Tier 2-4 Indian loan applications over an 89-day window starting 2026-09-01, with 287 ring members (5.74%, set within the challenge's 2%-10% rule; public RBI fraud statistics cover Rs. 1 lakh+ frauds and do not establish a small-ticket base rate) across 13 rings. Generated deterministically (seed 42) using only fields permitted under RBI (Digital Lending) Directions, 2025 and Google Play Personal Loans policy (no contacts, call logs, SMS, or real PII).

Background traffic adapts PaySim/AMLSim methodology: mixed-rounded Rs. 1,000-50,000 tickets, 24-hour diurnal curves with payday/promo spikes, strict 1-to-1 account-to-IFSC binding with ~5% honest domestic-migration IFSC/PIN mismatches, and low-degree benign reuse (shared family phones, rare joint accounts, single-PIN web kiosks, SIM upgrades, and repeat honest borrowers with occasional name variants). Honest look-alikes are included: agent kiosk sessions, relatives sharing a phone in one evening and reissued mobile numbers; their rates are our assumptions, not public statistics.

Fraud rings keep most payout/SIM degrees <= 3 via chains/loops and include zero-entity lockstep members:

Attack family: shared payout account (compact mule funnel and low-degree chained payout rings)
Attack family: device and SIM farm (bridged handsets, small SIM ring, rotating phone pool, and low-degree device-SIM relay chain)
Attack family: temporal coordinated burst (HoloScope-inspired spike-and-drop and multi-peak waves with hidden lockstep members)
Attack family: multi-relational AML-inspired patterns (degree-2 closed cyclic chain and low-degree scatter-gather adapted from AMLSim)
Attack family: identity camouflage (zero exact ID reuse: fuzzy name/DOB clones in a tight burst; in another ring one person applies 12 times from new PINs)

All rows follow the 11-column schema; labels and audit metadata are strictly separated.
