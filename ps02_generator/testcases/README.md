# PS-02 Synthetic Test Set

5000 synthetic Indian loan applications over a 89-day window starting 2026-09-01, with 292 ring members (5.84%) across 11 coordinated rings. Generated deterministically with seed 42 using non-operational identifiers only (no contacts, call logs, SMS, or real PII).

Legitimate traffic includes realistic household and shared-environment reuse (family shared devices, joint payout accounts, assisted/kiosk hubs, SIM upgrades, and repeat honest borrowers) alongside random early-month and promotional activity bumps.

Fraud rings are generated subgraph-first, shuffled prior to ID assignment, and blended with FRAUDAR/CARE-GNN-inspired feature and relation camouflage (including partial link drops and incidental kiosk overlap):

Attack family: shared payout account (rings funneling multiple applicants into 1-3 mule payout accounts across short bursts, multi-day clusters, and distributed low-and-slow schedules)
Attack family: device and SIM farm (shared handset with fresh SIMs, rotating SIM-box pool across devices, and overlapping multi-peak device-SIM matrices with mixed identity mutations)
Attack family: temporal coordinated burst (multi-peak wave rings and bridged twin sub-clusters inspired by HoloScope spike and drop dynamics)
Attack family: multi-relational AML-inspired patterns (application-to-entity scatter-gather, closed cyclic device-SIM-payout loops with low max degree, and gather-scatter bipartite projections adapted from AMLSim without fabricated transaction histories)

All rows conform strictly to the PS-02 schema (`applications.csv`: 11 columns; `labels.csv`: `application_id,ring_id` for ring members only). Labels and attack-family audit metadata are strictly separated from `applications.csv`.
