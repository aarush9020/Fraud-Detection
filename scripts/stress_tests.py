#!/usr/bin/env python3
"""Stress tests for unseen attack patterns, honest sharing and changed relationship patterns (offline only).

Part 1 plants patterns that no generator in this repo produces into honest background traffic.
Part 2 alters the fraud rows of freshly generated datasets (labels are used only to choose which rows
to alter and to score).
"""
from __future__ import annotations

import datetime as dt
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_detectors import measure, read, ring_analysis, truth_of  # noqa: E402
from src.config import GeneratorConfig  # noqa: E402
from src.detector import score_applications as improved  # noqa: E402
from src.detector_v5_baseline import score_applications as baseline  # noqa: E402
from src.pipeline import generate_dataset  # noqa: E402

FIRST = ["Aarav", "Bina", "Charu", "Deepak", "Ekta", "Firoz", "Geeta", "Hitesh", "Indu", "Jai", "Kiran",
         "Leela", "Manoj", "Neha", "Omkar", "Priya", "Rahul", "Sunita", "Tarun", "Usha", "Vikram", "Zoya"]
LAST = ["Arora", "Banerjee", "Chauhan", "Deshmukh", "Ghosh", "Iyer", "Joshi", "Kapoor", "Menon", "Nair",
        "Pillai", "Reddy", "Shetty", "Thakur", "Trivedi", "Verma", "Bajaj", "Kulkarni", "Sethi", "Mishra"]
START = dt.datetime(2026, 9, 1)


class World:
    def __init__(self, seed: int):
        self.r = random.Random(seed)
        self.n = 0
        self.rows, self.truth = [], {}

    def uid(self, kind):
        self.n += 1
        return f"{kind}{self.n:07d}"

    def pin(self):
        return str(self.r.randrange(110001, 855999))

    def when(self, day=None, hour=None):
        day = self.r.randrange(0, 80) if day is None else day
        hour = self.r.randrange(7, 22) if hour is None else hour
        return START + dt.timedelta(days=day, hours=hour, minutes=self.r.randrange(60))

    def add(self, ts, last=None, pin=None, dev=None, sim=None, pay=None, channel="android", ring=None, ifsc=None):
        app = self.uid("A")
        self.rows.append({
            "application_id": app, "ts": ts.strftime("%Y-%m-%dT%H:%M:%S"),
            "name": f"{self.r.choice(FIRST)} {last or self.r.choice(LAST)}",
            "dob": str(dt.date(1960, 1, 1) + dt.timedelta(days=self.r.randrange(0, 15500))),
            "pin_code": pin or self.pin(), "device_id": dev or self.uid("d"), "sim_hash": sim or self.uid("s"),
            "payout_account_hash": pay or self.uid("p"), "ifsc": ifsc or f"SBIN0{self.r.randrange(10**6):06d}",
            "amount": str(self.r.randrange(2, 60) * 500), "channel": channel,
        })
        if ring:
            self.truth[app] = ring


# ---- fraud patterns not produced by any generator here ------------------------------------------
def sim_payout_ladder(w, ring):
    day, sim, pay = w.r.randrange(70), w.uid("s"), w.uid("p")
    for j in range(8):
        if j % 2:
            pay = w.uid("p")  # keeps the previous SIM
        elif j:
            sim = w.uid("s")  # keeps the previous payout account
        w.add(w.when(day + j // 2), sim=sim, pay=pay, ring=ring)


def device_rotation_pool(w, ring):
    day, pin = w.r.randrange(70), w.pin()
    for d in range(4):
        dev = w.uid("d")
        for _ in range(3):
            w.add(w.when(day + d // 2), pin=pin, dev=dev, ring=ring)


def slow_drip_account(w, ring):
    pay = w.uid("p")
    for j in range(8):
        w.add(w.when(j * 9 + w.r.randrange(5)), pay=pay, ring=ring)


def daytime_web_farm(w, ring):
    """Deliberately identical in shape to an honest kiosk session."""
    pin, dev, base = w.pin(), w.uid("d"), w.when(hour=10)
    for j in range(6):
        w.add(base + dt.timedelta(minutes=20 * j), pin=pin, dev=dev, channel="web", ring=ring)


def same_branch_mules(w, ring):
    ifsc, base = f"UTIB0{w.r.randrange(10**6):06d}", w.when()
    for j in range(8):
        w.add(base + dt.timedelta(minutes=7 * j), ifsc=ifsc, ring=ring)


def pin_hopping_clones(w, ring):
    """Two identities re-used with typos from changing PINs; every identifier is fresh."""
    people = [(w.r.choice(FIRST), w.r.choice(LAST), dt.date(1965, 1, 1) + dt.timedelta(days=w.r.randrange(13000)))
              for _ in range(2)]
    base = w.when()
    for j in range(8):
        first, last, dob = people[j % 2]
        first = w.r.choice([first, first + first[-1], first[0] + "."])
        w.add(base + dt.timedelta(minutes=35 * j), ring=ring)
        w.rows[-1].update(name=f"{first} {last}", dob=str(dob + dt.timedelta(days=w.r.randrange(3))))


# ---- honest sharing -----------------------------------------------------------------------------
def family_over_days(w):
    last, pin, dev, day = w.r.choice(LAST), w.pin(), w.uid("d"), w.r.randrange(60)
    for j in range(4):
        w.add(w.when(day + 2 * j), last=last, pin=pin, dev=dev)


def family_same_evening(w):
    last, pin, dev, base = w.r.choice(LAST), w.pin(), w.uid("d"), w.when(hour=18)
    for j in range(4):
        w.add(base + dt.timedelta(minutes=30 * j), last=last, pin=pin, dev=dev)


def family_joint_account(w):
    last, pin, pay, day = w.r.choice(LAST), w.pin(), w.uid("p"), w.r.randrange(60)
    for j in range(3):
        w.add(w.when(day + 3 * j), last=last, pin=pin, pay=pay)


def kiosk_web_morning(w):
    pin, dev, base = w.pin(), w.uid("d"), w.when(hour=9)
    for j in range(5):
        w.add(base + dt.timedelta(minutes=25 * j), pin=pin, dev=dev, channel="web")


def kiosk_android_morning(w):
    pin, dev, base = w.pin(), w.uid("d"), w.when(hour=9)
    for j in range(5):
        w.add(base + dt.timedelta(minutes=25 * j), pin=pin, dev=dev, channel="android")


def reissued_sim(w):
    sim = w.uid("s")
    for day in (5, 40, 75):
        w.add(w.when(day), sim=sim)


FRAUD = (sim_payout_ladder, device_rotation_pool, slow_drip_account, daytime_web_farm, same_branch_mules,
         pin_hopping_clones)
HONEST = (family_over_days, family_same_evening, family_joint_account, kiosk_web_morning,
          kiosk_android_morning, reissued_sim)
INSTANCES = 10


def world_for(pattern, seed, fraud):
    w = World(seed)
    for _ in range(1500):
        w.add(w.when())
    for k in range(INSTANCES):
        first = len(w.rows)
        pattern(w, f"F{k}") if fraud else pattern(w)
        if not fraud:
            for row in w.rows[first:]:
                row["_group"] = k
    return w


def part1():
    print("Part 1a: fraud patterns no generator here produces (10 rings each)")
    print(f"  {'pattern':24s}{'rings found old':>16s}{'new':>6s}{'app recall@2%FPR':>19s}")
    for i, pattern in enumerate(FRAUD):
        w = world_for(pattern, 500 + i, fraud=True)
        old, new = measure(w.rows, w.truth, baseline)[0], measure(w.rows, w.truth, improved)[0]
        print(f"  {pattern.__name__:24s}{old['matched_rings']:>13d}/10{new['matched_rings']:>3d}/10"
              f"{new['recall_at_2fpr']:>19.2f}")
    print("\nPart 1b: honest sharing (10 groups each); groups with 2+ members placed in a ring")
    print(f"  {'pattern':24s}{'old':>8s}{'new':>8s}")
    for i, pattern in enumerate(HONEST):
        w = world_for(pattern, 900 + i, fraud=False)
        groups = [r.pop("_group", None) for r in w.rows]
        flagged = []
        for detector in (baseline, improved):
            _, rings = detector(w.rows)
            flagged.append(sum(sum(1 for g, ring in zip(groups, rings) if g == k and ring) >= 2
                               for k in range(INSTANCES)))
        print(f"  {pattern.__name__:24s}{flagged[0]:>5d}/10{flagged[1]:>5d}/10")


def perturb(rows, truth, kind, seed):
    r = random.Random(seed)
    rows = [dict(x) for x in rows]
    fraud = [x for x in rows if x["application_id"] in truth]
    if kind.startswith("hide"):
        share = int(kind[4:]) / 100
        for n, x in enumerate(fraud):
            for field in ("device_id", "sim_hash", "payout_account_hash"):
                if r.random() < share:
                    x[field] = f"hidden{field[:2]}{n}"
    elif kind == "timing x3":
        start = {}
        for x in sorted(fraud, key=lambda y: y["ts"]):
            t = dt.datetime.fromisoformat(x["ts"])
            first = start.setdefault(truth[x["application_id"]], t)
            x["ts"] = (first + (t - first) * 3).strftime("%Y-%m-%dT%H:%M:%S")
    elif kind == "random PINs":
        pins = [x["pin_code"] for x in rows]
        for x in fraud:
            x["pin_code"] = r.choice(pins)
    elif kind == "all web":
        for x in fraud:
            x["channel"] = "web"
    return rows


def part2():
    seeds = (2001, 2002, 2003, 2004, 2005)
    base = []
    with tempfile.TemporaryDirectory() as tmp:
        for s in seeds:
            paths, _, _ = generate_dataset(GeneratorConfig(seed=s), output_dir=Path(tmp) / str(s), write_report=False)
            base.append((s, read(paths["applications_csv"]), truth_of(read(paths["labels_csv"]))))
    print(f"\nPart 2: altered relationship patterns (mean of seeds {seeds[0]}-{seeds[-1]})")
    print(f"  {'change to fraud rows':22s}" + "".join(f"{h:>20s}" for h in
          ("recall@2%FPR", "ring precision", "ring recall", "score")))
    print(f"  {'':22s}" + "".join(f"{'old -> new':>20s}" for _ in range(4)))
    for kind in ("none", "hide25", "hide50", "timing x3", "random PINs", "all web"):
        res = {"old": [], "new": []}
        for s, rows, truth in base:
            altered = perturb(rows, truth, kind, s)
            for label, det in (("old", baseline), ("new", improved)):
                res[label].append(measure(altered, truth, det)[0])
        cells = []
        for key in ("recall_at_2fpr", "ring_precision", "ring_recall", "score"):
            a, b = (sum(m[key] for m in res[v]) / len(seeds) for v in ("old", "new"))
            fmt = ".1f" if key == "score" else ".3f"
            cells.append(f"{a:{fmt}} -> {b:{fmt}}")
        print(f"  {kind:22s}" + "".join(f"{c:>20s}" for c in cells))


if __name__ == "__main__":
    part1()
    part2()
