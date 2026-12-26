#!/usr/bin/env python3
"""Blind stress-test generator (Generator 4) for PS-02.

Written AFTER the V5 detector rules were frozen and evaluated once, so its scores are a held-out
check rather than a tuning target. It deliberately uses different name pools, PIN codes, ring
designs and benign traps from src/pipeline.py and src/alt_generator.py, including traps aimed at
the V5 rules themselves:

  Benign traps
    * kiosk_morning_burst  : assisted-service operator files 3-6 loans for different villagers in one
                             morning from one web device, one PIN  (stresses the burst rule)
    * joint_family         : 2-5 relatives, one surname, sharing a phone and sometimes a joint payout
                             account, applying over days            (stresses the household rule)
    * repeat_borrower      : same person, same device/SIM/account, 2-3 loans >= 3 weeks apart
    * recycled_sim         : telecom reissues a number to a stranger months later

  Fraud families (labelled)
    * mule_payout          : 8-20 unrelated people, 1-2 payout accounts, within a day
    * device_farm_mutated  : 2-3 phones, fresh SIM each time, typo'd names of 2-4 identities, hours
    * micro_phone_burst    : 3-4 different people on one phone within an hour, mixed PINs
    * relay_chain          : each application shares exactly one identifier with the next, 2-3 weeks
    * clone_no_ids         : zero identifier reuse; typo'd names + near-identical DOB in a 2-hour burst

Usage: python scripts/blind_generator.py --seed 9001 --out blind_9001
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
from datetime import datetime, timedelta
from pathlib import Path

FIRST = ["Aditya", "Bhavna", "Chetan", "Devika", "Eshan", "Farhan", "Gauri", "Harish", "Ishita",
         "Jatin", "Kalpana", "Lokesh", "Madhuri", "Naveen", "Ojas", "Pallavi", "Qasim", "Rekha",
         "Sameer", "Tanvi", "Uday", "Varsha", "Waseem", "Yamini", "Zubin", "Anil", "Babita",
         "Girish", "Hemlata", "Imran", "Jyoti", "Kunal", "Lata", "Mohan", "Nirmala", "Pankaj"]
LAST = ["Agarwal", "Bose", "Chaudhary", "Dixit", "Excel", "Fernandes", "Goswami", "Hegde",
        "Iyengar", "Jain", "Kamath", "Lal", "Malhotra", "Negi", "Ojha", "Pandey", "Qureshi",
        "Rathod", "Sinha", "Tiwari", "Upadhyay", "Vora", "Wadhwa", "Yadav", "Zaidi", "Bhatt",
        "Chopra", "Dutta", "Gill", "Khanna", "Mahajan", "Nath", "Prasad", "Rana", "Saxena"]
PINS = ["208001", "211001", "273001", "243001", "284001", "331001", "334001", "342001", "362001",
        "396001", "413001", "431001", "444001", "456001", "474001", "482001", "492001", "495001",
        "503001", "505001", "516001", "518001", "533001", "585101", "590001", "606001", "613001",
        "628001", "673001", "686001", "691001", "713101", "721101", "742101", "757001", "768001",
        "783301", "792001", "797001", "799001"]
BANKS = ["SBIN", "PUNB", "BKID", "UBIN", "CNRB", "IOBA", "UCBA", "HDFC", "ICIC", "UTIB", "KKBK",
         "YESB", "IDFB", "INDB", "FDRL", "KARB", "SIBL", "CBIN", "MAHB", "PSIB"]
AMOUNTS = [1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 7500, 8000, 10000, 12000, 15000,
           18000, 20000, 25000, 30000, 35000, 40000, 50000]
AMOUNT_W = [6, 5, 8, 6, 8, 7, 10, 6, 5, 5, 8, 4, 6, 2, 4, 3, 2, 1, 1, 1]

START = datetime(2026, 9, 1)
DAYS = 90


class Gen:
    def __init__(self, seed: int):
        self.r = random.Random(seed)
        self.seed = seed
        self.k = 0
        self.rows = []
        self.labels = []
        self.families = {}

    # ---------- identifiers ----------
    def _h(self, kind: str) -> str:
        self.k += 1
        h = hashlib.sha1(f"blind:{self.seed}:{kind}:{self.k}".encode()).hexdigest()[:16]
        return ("dv_" + h) if kind == "dev" else h

    def account(self):
        return self._h("acc"), f"{self.r.choice(BANKS)}0{self.r.randint(0, 999999):06d}"

    # ---------- people ----------
    def person(self, last=None, pin=None):
        return {
            "name": f"{self.r.choice(FIRST)} {last or self.r.choice(LAST)}",
            "dob": (START - timedelta(days=self.r.randint(21 * 365, 62 * 365))).date(),
            "pin": pin or self.r.choice(PINS),
        }

    def typo(self, name: str) -> str:
        first, last = name.split(" ", 1)
        m = self.r.choice(["init", "dropchar", "dupchar", "swap", "midinit", "same"])
        if m == "init":
            return f"{first[0]}. {last}"
        if m == "dropchar" and len(last) > 4:
            j = self.r.randint(1, len(last) - 2)
            return f"{first} {last[:j]}{last[j + 1:]}"
        if m == "dupchar":
            return f"{first}{first[-1]} {last}"
        if m == "swap" and len(first) > 3:
            j = self.r.randint(1, len(first) - 3)
            return f"{first[:j]}{first[j + 1]}{first[j]}{first[j + 2:]} {last}"
        if m == "midinit":
            return f"{first} {self.r.choice('KRSMP')}. {last}"
        return name

    # ---------- time ----------
    def day_ts(self, day: int, night=False):
        if night:
            hour = self.r.choice([0, 1, 2, 3, 4, 23])
        else:
            hour = min(23, max(6, int(self.r.gauss(14, 4))))
        return START + timedelta(days=day, hours=hour, minutes=self.r.randint(0, 59),
                                 seconds=self.r.randint(0, 59))

    def add(self, p, ts, dev, sim, acc, ifsc, channel=None, ring=None, family="honest"):
        if ts >= START + timedelta(days=DAYS):
            ts = START + timedelta(days=DAYS - 1, hours=20)
        self.rows.append({
            "ts": ts, "name": p["name"], "dob": str(p["dob"]), "pin_code": p["pin"],
            "device_id": dev, "sim_hash": sim, "payout_account_hash": acc, "ifsc": ifsc,
            "amount": self.r.choices(AMOUNTS, AMOUNT_W)[0],
            "channel": channel or self.r.choices(["android", "web", "ios"], [0.80, 0.12, 0.08])[0],
            "_ring": ring, "_family": family,
        })

    # ---------- benign ----------
    def honest(self, n):
        for _ in range(n):
            acc, ifsc = self.account()
            self.add(self.person(), self.day_ts(self.r.randint(0, DAYS - 1), night=self.r.random() < 0.05),
                     self._h("dev"), self._h("sim"), acc, ifsc)

    def kiosk_morning_burst(self, n):
        for _ in range(n):
            pin = self.r.choice(PINS)
            dev = self._h("dev")
            base = self.day_ts(self.r.randint(0, DAYS - 2)).replace(hour=self.r.randint(9, 11))
            for j in range(self.r.randint(3, 6)):
                acc, ifsc = self.account()
                self.add(self.person(pin=pin), base + timedelta(minutes=j * self.r.randint(12, 35)),
                         dev, self._h("sim"), acc, ifsc, channel="web", family="kiosk_morning_burst")

    def joint_family(self, n):
        for _ in range(n):
            last, pin = self.r.choice(LAST), self.r.choice(PINS)
            dev = self._h("dev")
            joint_acc = self.account() if self.r.random() < 0.4 else None
            day = self.r.randint(0, DAYS - 20)
            used = set()
            for j in range(self.r.randint(2, 5)):
                p = self.person(last=last, pin=pin)
                while p["name"].split()[0] in used:
                    p = self.person(last=last, pin=pin)
                used.add(p["name"].split()[0])
                acc, ifsc = joint_acc if (joint_acc and j < 2) else self.account()
                self.add(p, self.day_ts(day + j * self.r.randint(1, 5)), dev, self._h("sim"), acc, ifsc,
                         channel="android", family="joint_family")

    def repeat_borrower(self, n):
        for _ in range(n):
            p = self.person()
            dev, sim = self._h("dev"), self._h("sim")
            acc, ifsc = self.account()
            day = self.r.randint(0, 30)
            for j in range(self.r.randint(2, 3)):
                self.add(p, self.day_ts(day + j * self.r.randint(21, 30)), dev, sim, acc, ifsc,
                         family="repeat_borrower")

    def recycled_sim(self, n):
        for _ in range(n):
            sim = self._h("sim")
            for day in (self.r.randint(0, 15), self.r.randint(60, 88)):
                acc, ifsc = self.account()
                self.add(self.person(), self.day_ts(day), self._h("dev"), sim, acc, ifsc,
                         family="recycled_sim")

    # ---------- fraud ----------
    def _ring(self, family):
        rid = f"B{len(self.families) + 1:02d}"
        self.families[rid] = family
        return rid

    def mule_payout(self):
        rid = self._ring("mule_payout")
        accs = [self.account() for _ in range(self.r.randint(1, 2))]
        base = self.day_ts(self.r.randint(3, DAYS - 3))
        for j in range(self.r.randint(8, 20)):
            acc, ifsc = self.r.choice(accs)
            self.add(self.person(), base + timedelta(minutes=j * self.r.randint(10, 70)),
                     self._h("dev"), self._h("sim"), acc, ifsc, ring=rid, family="mule_payout")

    def device_farm_mutated(self):
        rid = self._ring("device_farm_mutated")
        devs = [self._h("dev") for _ in range(self.r.randint(2, 3))]
        pin = self.r.choice(PINS)
        ids = [self.person(pin=pin) for _ in range(self.r.randint(2, 4))]
        base = self.day_ts(self.r.randint(3, DAYS - 3), night=True)
        for j in range(self.r.randint(6, 15)):
            src = self.r.choice(ids)
            p = dict(src, name=self.typo(src["name"]),
                     dob=src["dob"] + timedelta(days=self.r.choice([0, 0, 1, -1, 2])))
            acc, ifsc = self.account()
            self.add(p, base + timedelta(minutes=j * self.r.randint(6, 25)), devs[j % len(devs)],
                     self._h("sim"), acc, ifsc, channel="android", ring=rid, family="device_farm_mutated")

    def micro_phone_burst(self):
        rid = self._ring("micro_phone_burst")
        dev = self._h("dev")
        base = self.day_ts(self.r.randint(3, DAYS - 3))
        for j in range(self.r.randint(3, 4)):
            acc, ifsc = self.account()
            self.add(self.person(), base + timedelta(minutes=j * self.r.randint(5, 15)), dev,
                     self._h("sim"), acc, ifsc, ring=rid, family="micro_phone_burst")

    def relay_chain(self):
        rid = self._ring("relay_chain")
        day = self.r.randint(3, DAYS - 25)
        dev, sim = self._h("dev"), self._h("sim")
        acc, ifsc = self.account()
        for j in range(self.r.randint(8, 14)):
            keep = j % 3  # 0 keep device, 1 keep SIM, 2 keep account
            if keep != 0:
                dev = self._h("dev")
            if keep != 1:
                sim = self._h("sim")
            if keep != 2:
                acc, ifsc = self.account()
            self.add(self.person(), self.day_ts(day + j * self.r.randint(1, 2)), dev, sim, acc, ifsc,
                     ring=rid, family="relay_chain")

    def clone_no_ids(self):
        rid = self._ring("clone_no_ids")
        pin = self.r.choice(PINS)
        ids = [self.person(pin=pin) for _ in range(2)]
        base = self.day_ts(self.r.randint(3, DAYS - 3))
        for j in range(self.r.randint(6, 12)):
            src = ids[j % 2]
            p = dict(src, name=self.typo(src["name"]),
                     dob=src["dob"] + timedelta(days=self.r.choice([0, 1, -1, 2, -2])))
            acc, ifsc = self.account()
            self.add(p, base + timedelta(minutes=j * self.r.randint(4, 12)), self._h("dev"),
                     self._h("sim"), acc, ifsc, channel="android", ring=rid, family="clone_no_ids")

    # ---------- assemble ----------
    def build(self, n_total=5000):
        for _ in range(3):
            self.mule_payout()
        for _ in range(3):
            self.device_farm_mutated()
        for _ in range(4):
            self.micro_phone_burst()
        for _ in range(2):
            self.relay_chain()
        for _ in range(2):
            self.clone_no_ids()
        self.kiosk_morning_burst(14)
        self.joint_family(45)
        self.repeat_borrower(30)
        self.recycled_sim(12)
        self.honest(n_total - len(self.rows))
        self.rows.sort(key=lambda x: x["ts"])
        out = []
        for i, row in enumerate(self.rows, 1):
            aid = f"BL{i:05d}"
            row["application_id"] = aid
            row["ts"] = row["ts"].strftime("%Y-%m-%dT%H:%M:%S")
            if row["_ring"]:
                self.labels.append({"application_id": aid, "ring_id": row["_ring"]})
            out.append(row)
        return out


COLS = ["application_id", "ts", "name", "dob", "pin_code", "device_id", "sim_hash",
        "payout_account_hash", "ifsc", "amount", "channel"]


def generate(seed: int, out_dir: Path):
    g = Gen(seed)
    rows = g.build()
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "applications.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with (out_dir / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["application_id", "ring_id"])
        w.writeheader()
        w.writerows(g.labels)
    with (out_dir / "families.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["application_id", "family"])
        for row in rows:
            w.writerow([row["application_id"], row["_family"]])
    return len(rows), len(g.labels), len(g.families)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--out", default="blind_9001")
    a = ap.parse_args()
    print(generate(a.seed, Path(a.out)))
