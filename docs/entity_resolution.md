# Entity Resolution Specification (`src/entity_resolution.py`)

## When Are Two Devices, Two SIMs, or Two Accounts "The Same"?

1. **Tier 1 — Hard Deterministic Match (Opaque Identifiers, Confidence = 1.0)**
   - **Payout Account:** Two applications share the same payout account iff `payout_account_hash` is an exact non-empty string match. (Every synthetic account maps 1-to-1 to a single `ifsc`.)
   - **SIM:** Two applications share the same SIM iff `sim_hash` is an exact non-empty string match.
   - **Device:** Two applications share the same device iff `device_id` is an exact non-empty string match.
   - **Benign-Hub Suppression Rule:** Exact-match links are *not* propagated into fraud rings when the shared entity matches a benign profile: (a) assisted-service kiosk (`device_id` with >= 85% distinct SIMs & payouts, >= 12-18d span, low 48h burst, zero fuzzy identity clones), (b) honest repeat borrower (same name/DOB + same payout >= 72h apart), or (c) recycled SIM (2 unrelated borrowers >= 20d apart).

2. **Tier 2 — Soft Probabilistic Identity Link (Fellegi-Sunter, `prob >= 0.72`)**
   - Compares pairs within the same `pin_code` and `|dob_diff| <= 35 days`.
   - Computes additive log-likelihood weights:
     - **Lexical Name Match** (exact, bounded Levenshtein <= 2, initial collapse, dropped vowels, adjacent transposition) scaled by **Term-Frequency (TF) surname rarity** so common Indian surnames (`Sharma`, `Kumar`, `Singh`) contribute weaker evidence than rare surnames.
     - **Indic Soundex Phonetic Code** (`Sharma`/`Sarma`) used strictly as **one weak auxiliary signal (`+0.15` to `+0.35`)** — never sufficient to merge alone, avoiding Indian phonetic false merges (e.g., `Vipin` vs. `Bipin`).
     - **DOB Proximity** (`+3.2` for <= 2d, `+1.8` for <= 7d, `+0.8` for <= 35d) + **TF-weighted PIN match**.

3. **Tier 3 — Contextual Signals Only (Never Merges Alone)**
   - Shared `pin_code`, `ifsc`, `channel`, or `amount` never merge two applications by themselves.

4. **Cluster-level timing rules (V5, `src/detector.py`)**
   - **Burst ring:** 3-12 linked applications whose timestamps all fall inside 3 hours, **and** at least one of: >= 2 PIN codes, both Android and iOS on one device ID, or >= 4 applications. The cluster is marked a ring with confidence >= 0.34.
   - **Honest household:** <= 5 applications, one surname, one PIN, every application on its own SIM, median gap between consecutive applications >= 2 hours, and no same-person clone pair (fuzzy name + DOB within 35 days) closer than 72 hours. The cluster is never emitted as a ring.
   - **Fragment merge:** two fuzzy-identity pods with the same dominant PIN merge only if their activity windows are <= 6 hours apart, or <= 72 hours apart *and* they share an IFSC branch.
