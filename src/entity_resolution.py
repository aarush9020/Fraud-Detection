"""Probabilistic Entity Resolution (Fellegi-Sunter / Splink-inspired) with Indian Name Handling.

Explicit Entity Resolution Rules (documented in docs/entity_resolution.md):
  - Tier 1 (Hard Deterministic, weight = 1.0): Exact match on opaque non-empty
    payout_account_hash, sim_hash, or device_id (subject to benign-hub filtering).
  - Tier 2 (Soft Probabilistic, Fellegi-Sunter log-likelihood ratio):
    Combines bounded Levenshtein / initial / dropped-vowel name similarity,
    Term-Frequency (TF) surname rarity adjustment, DOB proximity (<= 35 days),
    shared PIN code, and Indic Soundex phonetic code (used strictly as a WEAK
    auxiliary signal to avoid Indian phonetic false merges such as Vipin/Bipin).
  - Tier 3 (Context Only, never merges alone): Same PIN code, IFSC, or amount.
"""
from __future__ import annotations

from collections import Counter
import math
import re
import unicodedata
from typing import Dict, List, Tuple


def norm_name_tokens(name: str) -> Tuple[str, str]:
    # Letters and combining marks of any script are kept, so a Devanagari name does not become empty
    # (every empty surname would look like one family).
    text = unicodedata.normalize("NFC", str(name).lower())
    cleaned = "".join(ch if unicodedata.category(ch)[0] in "LM" else " " for ch in text)
    parts = [p for p in cleaned.split() if p]
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], parts[0]
    return parts[0], parts[-1]


def indic_soundex_code(token: str) -> str:
    """Lightweight Indic-adapted phonetic code (Sharma/Sarma, Verma/Warma, etc.).

    Used strictly as ONE WEAK signal in Fellegi-Sunter scoring, never as a
    standalone merge rule (e.g., Vipin and Bipin map close phonetically but are
    distinct Indian given names).
    """
    t = re.sub(r"[^a-z]", "", token.lower())
    if not t:
        return ""
    # Normalize common Indian transliteration equivalences
    t = t.replace("sh", "s").replace("ph", "f").replace("bh", "b").replace("dh", "d")
    t = t.replace("th", "t").replace("kh", "k").replace("gh", "g").replace("ch", "c")
    t = t.replace("w", "v").replace("ee", "i").replace("oo", "u")
    mapping = {
        "b": "1", "f": "1", "p": "1", "v": "1",
        "c": "2", "g": "2", "j": "2", "k": "2", "q": "2", "s": "2", "x": "2", "z": "2",
        "d": "3", "t": "3",
        "l": "4",
        "m": "5", "n": "5",
        "r": "6",
    }
    first = t[0]
    out = [first]
    prev = mapping.get(first, "")
    for ch in t[1:]:
        code = mapping.get(ch, "")
        if code and code != prev:
            out.append(code)
            prev = code
        elif not code:
            prev = ""
        if len(out) >= 4:
            break
    return "".join(out).ljust(4, "0")


def levenshtein_le2(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 3
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            v = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = v
            if v < row_min:
                row_min = v
        if row_min > 2:
            return 3
        prev = curr
    return prev[lb]


def names_fuzzy_match(f1: str, l1: str, f2: str, l2: str) -> float:
    """Return lexical similarity in [0, 1] for mutated Indian names."""
    if not f1 or not f2:
        return 0.0
    if f1 == f2 and l1 == l2:
        return 1.0
    l_dist = levenshtein_le2(l1, l2)
    f_dist = levenshtein_le2(f1, f2)
    l_close = (l_dist <= 1) or (len(l1) >= 4 and len(l2) >= 4 and l_dist <= 2)
    f_close = (f_dist <= 1) or (len(f1) >= 4 and len(f2) >= 4 and f_dist <= 2)

    if l_close and (len(f1) == 1 or len(f2) == 1) and f1[0] == f2[0]:
        return 0.85
    if f_close and (len(l1) == 1 or len(l2) == 1) and l1[0] == l2[0]:
        return 0.85
    if l_close and f_close:
        return 0.92 if (l_dist + f_dist) <= 1 else 0.82
    if l_close and len(f1) == len(f2) and len(f1) >= 4 and sorted(f1) == sorted(f2):
        if sum(1 for a, b in zip(f1, f2) if a != b) == 2:
            return 0.88
    if l_close and f1[0] == f2[0]:
        v1 = re.sub(r"[aeiou]", "", f1[1:])
        v2 = re.sub(r"[aeiou]", "", f2[1:])
        if v1 and v1 == v2:
            return 0.84
    return 0.0


def build_term_frequency_tables(lasts: List[str], pins: List[str]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute Splink-style term-frequency rarity weights in [0.4, 1.4]."""
    n = max(1, len(lasts))
    last_cnt = Counter(lasts)
    pin_cnt = Counter(pins)
    # Rare surnames get higher log-odds weight; common surnames (Sharma/Kumar/Singh) get discounted
    last_tf = {k: min(1.35, max(0.50, math.log2(n / max(1, c)) / 8.0)) for k, c in last_cnt.items()}
    pin_tf = {k: min(1.25, max(0.60, math.log2(n / max(1, c)) / 7.5)) for k, c in pin_cnt.items()}
    return last_tf, pin_tf


def fellegi_sunter_identity_score(
    f1: str, l1: str, dob1: int, pin1: str,
    f2: str, l2: str, dob2: int, pin2: str,
    last_tf: Dict[str, float],
    pin_tf: Dict[str, float],
) -> Tuple[float, dict]:
    """Compute Fellegi-Sunter log-likelihood match score & evidence breakdown for two applicants."""
    dob_diff = abs(dob1 - dob2)
    if dob_diff > 35:
        return 0.0, {}

    lex_sim = names_fuzzy_match(f1, l1, f2, l2)
    phon_last = (indic_soundex_code(l1) == indic_soundex_code(l2)) and len(l1) >= 3 and len(l2) >= 3
    phon_first = (indic_soundex_code(f1) == indic_soundex_code(f2)) and len(f1) >= 3 and len(f2) >= 3

    # Require lexical similarity >= 0.80 OR (exact/near DOB <= 2d AND strong phonetic match on both names)
    if lex_sim < 0.80 and not (dob_diff <= 2 and phon_last and phon_first and f1[0] == f2[0]):
        return 0.0, {}

    # Fellegi-Sunter additive log-odds evidence
    w_name = (3.6 * lex_sim if lex_sim >= 0.80 else 1.8) * last_tf.get(l1, 1.0)
    w_phon = 0.35 if (phon_last and phon_first) else (0.15 if phon_last else 0.0)  # Weak signal only
    w_dob = 3.2 if dob_diff <= 2 else (1.8 if dob_diff <= 7 else 0.8)
    w_pin = (1.6 * pin_tf.get(pin1, 1.0)) if pin1 == pin2 else -1.5

    total_llr = w_name + w_phon + w_dob + w_pin
    prob = 1.0 / (1.0 + math.exp(-(total_llr - 4.8)))
    evidence = {
        "lex_sim": round(lex_sim, 3),
        "dob_diff_days": dob_diff,
        "w_name_tf": round(w_name, 2),
        "w_phonetic": round(w_phon, 2),
        "w_dob": round(w_dob, 2),
        "w_pin_tf": round(w_pin, 2),
        "match_prob": round(prob, 4),
    }
    return prob, evidence
