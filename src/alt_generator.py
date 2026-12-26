"""Second independent PS-02 synthetic loan generator for cross-generator robustness testing.

Uses a completely separate PIN catalog, name vocabulary, temporal process, and 4 independent
attack topologies (payout_funnel, sim_swap_chain, device_carousel, lockstep_burst) so we can
verify that our detector generalizes across unseen generators and never overfits one generator.
"""
from __future__ import annotations

import datetime as dt
import hashlib
from typing import Tuple

import numpy as np
import pandas as pd

from .config import OFFICIAL_APPS_COLUMNS, OFFICIAL_LABELS_COLUMNS

ALT_PINS = [
    "342001", "334001", "244001", "202001", "474001", "482001", "492001",
    "769001", "756001", "585101", "577001", "686001", "670001", "636001",
]
ALT_FIRST = [
    "Pratik", "Raghav", "Saurav", "Tejas", "Uday", "Varad", "Yuvraj", "Zuber",
    "Bharti", "Charu", "Damini", "Esha", "Gauri", "Hema", "Ila", "Jaya",
]
ALT_LAST = [
    "Kulkarni", "Awasthi", "Chaturvedi", "Dixit", "Goswami", "Kaushik",
    "Lohia", "Mittal", "Narang", "Oza", "Parikh", "Qureshi", "Rathod", "Saxena",
]
ALT_BANKS = ["SBIN", "BARB", "CNRB", "PUNB", "HDFC", "ICIC"]


def _h(seed: int, kind: str, key: str) -> str:
    tok = hashlib.sha256(f"alt|{seed}|{kind}|{key}".encode()).hexdigest()[:16]
    return f"d_{tok}" if kind == "dev" else tok


def generate_alt_dataset(seed: int = 777, n_apps: int = 2500) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate an independent synthetic dataset (apps_df, labels_df, meta_df)."""
    rng = np.random.default_rng(seed)
    start = dt.datetime(2026, 9, 5, 0, 0, 0)
    pin_ifsc = {p: [f"{b}0{200000 + i * 10 + j:06d}" for j, b in enumerate(ALT_BANKS[:3])] for i, p in enumerate(ALT_PINS)}
    acc_ifsc = {}

    def get_ifsc(acc, pin):
        if acc not in acc_ifsc:
            acc_ifsc[acc] = str(rng.choice(pin_ifsc[pin]))
        return acc_ifsc[acc]

    def rand_ts(day_lo=0, day_hi=80):
        d = int(rng.integers(day_lo, day_hi + 1))
        hr = int(np.clip(round(rng.normal(14.5, 4.5)), 0, 23))
        return start + dt.timedelta(days=d, hours=hr, minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))

    def rand_amt():
        v = float(np.clip(rng.lognormal(9.3, 0.55), 1000, 50000))
        return int(round(v / 500.0) * 500) if rng.random() < 0.7 else int(round(v / 100.0) * 100)

    def rand_dob():
        age = int(rng.integers(22, 56))
        return (start - dt.timedelta(days=age * 365 + int(rng.integers(0, 365)))).strftime("%Y-%m-%d")

    rows = []
    seq = 0

    def next_seq():
        nonlocal seq
        seq += 1
        return seq

    # 1. Attack family A: payout_funnel (24 rows across 3 bridged accounts)
    p_accs = [_h(seed, "acc", f"af1_{j}") for j in range(3)]
    b_dev = _h(seed, "dev", "af1_bridge")
    base_d = 12
    for i in range(24):
        pin = str(rng.choice(ALT_PINS))
        acc = p_accs[i % 3]
        dev = b_dev if i < 3 else _h(seed, "dev", f"af1_{next_seq()}")
        rows.append({
            "ts": rand_ts(base_d, base_d + 2), "name": f"{rng.choice(ALT_FIRST)} {rng.choice(ALT_LAST)}",
            "dob": rand_dob(), "pin_code": pin, "device_id": dev,
            "sim_hash": _h(seed, "sim", f"af1_{next_seq()}"), "payout_account_hash": acc,
            "ifsc": get_ifsc(acc, pin), "amount": rand_amt(), "channel": str(rng.choice(["android", "web", "ios"], p=[0.75, 0.15, 0.10])),
            "ring_id": "AR1", "attack_family": "payout_funnel",
        })

    # 2. Attack family B: sim_swap_chain (24 rows, degree <= 3 chain)
    sims = [_h(seed, "sim", f"af2_{j}") for j in range(8)]
    devs = [_h(seed, "dev", f"af2_{j}") for j in range(8)]
    for i in range(24):
        pin = str(rng.choice(ALT_PINS))
        acc = _h(seed, "acc", f"af2_{next_seq()}")
        rows.append({
            "ts": rand_ts(25, 32), "name": f"{rng.choice(ALT_FIRST)} {rng.choice(ALT_LAST)}",
            "dob": rand_dob(), "pin_code": pin, "device_id": devs[(i // 3) % 8],
            "sim_hash": sims[((i + 2) // 3) % 8], "payout_account_hash": acc,
            "ifsc": get_ifsc(acc, pin), "amount": rand_amt(), "channel": "android",
            "ring_id": "AR2", "attack_family": "sim_swap_chain",
        })

    # 3. Attack family C: device_carousel (20 rows, 2 devices + 1 shared SIM bridge)
    c_devs = [_h(seed, "dev", f"af3_{j}") for j in range(2)]
    c_sim = _h(seed, "sim", "af3_bridge")
    for i in range(20):
        pin = ALT_PINS[3]
        acc = _h(seed, "acc", f"af3_{next_seq()}")
        rows.append({
            "ts": rand_ts(45, 48), "name": f"{rng.choice(ALT_FIRST)} {rng.choice(ALT_LAST)}",
            "dob": rand_dob(), "pin_code": pin, "device_id": c_devs[i % 2],
            "sim_hash": c_sim if i < 2 else _h(seed, "sim", f"af3_{next_seq()}"), "payout_account_hash": acc,
            "ifsc": get_ifsc(acc, pin), "amount": rand_amt(), "channel": "android",
            "ring_id": "AR3", "attack_family": "device_carousel",
        })

    # 4. Attack family D: lockstep_burst (24 rows, zero exact ID reuse, fuzzy names + same PIN + tight burst)
    pin_l = ALT_PINS[7]
    tmpls = [(f"{rng.choice(ALT_FIRST)} {rng.choice(ALT_LAST)}", rand_dob()) for _ in range(3)]
    center = start + dt.timedelta(days=62, hours=13)
    for i in range(24):
        bn, bd = tmpls[i % 3]
        f0, l0 = bn.split()
        m_name = f"{f0[0]}. {l0}" if i % 3 == 0 else (f"{f0} {l0[0]}" if i % 3 == 1 else f"{f0} {l0}{l0[-1]}")
        m_dob = (dt.date.fromisoformat(bd) + dt.timedelta(days=int(rng.choice([-1, 0, 1])))).isoformat()
        acc = _h(seed, "acc", f"af4_{next_seq()}")
        rows.append({
            "ts": center + dt.timedelta(minutes=int(rng.normal(0, 45)), seconds=int(rng.integers(0, 60))),
            "name": m_name, "dob": m_dob, "pin_code": pin_l,
            "device_id": _h(seed, "dev", f"af4_{next_seq()}"),
            "sim_hash": _h(seed, "sim", f"af4_{next_seq()}"),
            "payout_account_hash": acc, "ifsc": get_ifsc(acc, pin_l),
            "amount": rand_amt(), "channel": "android",
            "ring_id": "AR4", "attack_family": "lockstep_burst",
        })

    # Benign decoys (15 shared families + 5 web kiosks)
    for hh in range(15):
        pin = str(rng.choice(ALT_PINS))
        ln = str(rng.choice(ALT_LAST))
        dev = _h(seed, "dev", f"hh_{hh}")
        t0 = rand_ts(0, 50)
        for m in range(2):
            acc = _h(seed, "acc", f"hh_{next_seq()}")
            rows.append({
                "ts": t0 + dt.timedelta(days=m * 10), "name": f"{rng.choice(ALT_FIRST)} {ln}",
                "dob": rand_dob(), "pin_code": pin, "device_id": dev,
                "sim_hash": _h(seed, "sim", f"hh_{next_seq()}"), "payout_account_hash": acc,
                "ifsc": get_ifsc(acc, pin), "amount": rand_amt(), "channel": "android",
                "ring_id": "", "attack_family": "legit_family",
            })

    for k in range(5):
        pin = ALT_PINS[k]
        kdev = _h(seed, "dev", f"kiosk_{k}")
        for _ in range(7):
            acc = _h(seed, "acc", f"kiosk_{next_seq()}")
            rows.append({
                "ts": rand_ts(0, 80), "name": f"{rng.choice(ALT_FIRST)} {rng.choice(ALT_LAST)}",
                "dob": rand_dob(), "pin_code": pin, "device_id": kdev,
                "sim_hash": _h(seed, "sim", f"kiosk_{next_seq()}"), "payout_account_hash": acc,
                "ifsc": get_ifsc(acc, pin), "amount": rand_amt(), "channel": "web",
                "ring_id": "", "attack_family": "legit_kiosk",
            })

    # Honest background
    while len(rows) < n_apps:
        pin = str(rng.choice(ALT_PINS))
        acc = _h(seed, "acc", f"bg_{next_seq()}")
        rows.append({
            "ts": rand_ts(0, 82), "name": f"{rng.choice(ALT_FIRST)} {rng.choice(ALT_LAST)}",
            "dob": rand_dob(), "pin_code": pin,
            "device_id": _h(seed, "dev", f"bg_{next_seq()}"),
            "sim_hash": _h(seed, "sim", f"bg_{next_seq()}"),
            "payout_account_hash": acc, "ifsc": get_ifsc(acc, pin),
            "amount": rand_amt(), "channel": str(rng.choice(["android", "web", "ios"], p=[0.78, 0.12, 0.10])),
            "ring_id": "", "attack_family": "legit_solo",
        })

    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    df["ts"] = pd.to_datetime(df["ts"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    df.insert(0, "application_id", [f"ALT{i:05d}" for i in range(1, len(df) + 1)])
    apps_df = df[OFFICIAL_APPS_COLUMNS].copy()
    labels_df = df.loc[df["ring_id"] != "", OFFICIAL_LABELS_COLUMNS].copy()
    meta_df = df[["application_id", "ring_id", "attack_family"]].copy()
    return apps_df, labels_df, meta_df
