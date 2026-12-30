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

   - **Across PIN codes:** the same name (similarity >= 0.80) and birth date (within 3 days) used within 14 days links two applications, but only when at least 3 applications form such a group. One chance match is never enough.

3. **Tier 3 — Contextual Signals Only (Never Merges Alone)**
   - Shared `pin_code`, `ifsc`, `channel`, or `amount` never merge two applications by themselves. The one exception is a branch burst: 5 or more applications with different accounts at one IFSC within 3 hours, when a Poisson test against that branch's own rate gives p <= 1e-6.

4. **Group-level rules (V6)**
   - **Burst ring:** 3-12 linked applications inside 3 hours, and at least one of: 2 or more PIN codes, both Android and iOS, or 4 or more applications.
   - **Rotating phone pool:** 3 or more groups of strangers (3-6 applications each) that share one kind of identifier, in one PIN, with gaps of 48 hours or less, are one operation.
   - **Not listed as a ring** (their `fraud_score` is unchanged): one web terminal in one PIN where everyone has their own SIM and account, in one daytime session or spread over 12 or more days; one phone, one surname and one PIN with no look-alike identities; one SIM used by 3-4 strangers at least 20 days apart with nothing else shared.
   - **Fragments:** look-alike groups with the same main PIN merge when their activity is within 6 hours, or within 72 hours if they share an IFSC. Small groups sharing the same kind of identifier merge within 72 hours if they share a PIN or IFSC.
