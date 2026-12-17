"""Synthetic Indian applicant generator (self-contained, non-operational identifiers).

Inspired by Faker's en_IN locale design (without requiring external network downloads or Faker runtime).
Produces realistic latent demographic profiles (age, city, state, city_tier, employment_type,
monthly_income, upi_id) that drive correlated schema-valid observables (name, dob, pin_code,
ifsc, amount, channel).

Note on compliance (RBI Digital Lending Directions, 2025):
Never generates contact lists, call logs, SMS data, biometric data, or real PII.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# Regional city-tier catalog with real 6-digit Indian PIN code prefixes (synthetic branch/area suffixes).
# Weights represent a broad synthetic mix across Tier 1, Tier 2, and Tier 3 Indian lending hubs.
CITY_CATALOG: List[dict] = [
    # Tier 1 metros (weight sum ~0.46)
    {"city": "Delhi", "state": "DL", "tier": 1, "weight": 0.080, "pins": ["110001", "110016", "110025", "110059", "110075", "110085", "110092"]},
    {"city": "Mumbai", "state": "MH", "tier": 1, "weight": 0.075, "pins": ["400001", "400050", "400053", "400064", "400072", "400076", "400097"]},
    {"city": "Bengaluru", "state": "KA", "tier": 1, "weight": 0.070, "pins": ["560001", "560017", "560034", "560038", "560066", "560078", "560100"]},
    {"city": "Hyderabad", "state": "TS", "tier": 1, "weight": 0.060, "pins": ["500001", "500016", "500032", "500034", "500072", "500081", "500084"]},
    {"city": "Pune", "state": "MH", "tier": 1, "weight": 0.045, "pins": ["411001", "411007", "411014", "411028", "411038", "411045", "411057"]},
    {"city": "Chennai", "state": "TN", "tier": 1, "weight": 0.045, "pins": ["600001", "600017", "600028", "600040", "600042", "600096", "600119"]},
    {"city": "Kolkata", "state": "WB", "tier": 1, "weight": 0.045, "pins": ["700001", "700016", "700019", "700029", "700064", "700091", "700107"]},
    {"city": "Ahmedabad", "state": "GJ", "tier": 1, "weight": 0.040, "pins": ["380001", "380009", "380015", "380051", "380054", "380060"]},
    # Tier 2 cities (weight sum ~0.34)
    {"city": "Jaipur", "state": "RJ", "tier": 2, "weight": 0.038, "pins": ["302001", "302012", "302017", "302020", "302021"]},
    {"city": "Lucknow", "state": "UP", "tier": 2, "weight": 0.036, "pins": ["226001", "226010", "226012", "226016", "226022"]},
    {"city": "Faridabad", "state": "HR", "tier": 2, "weight": 0.030, "pins": ["121001", "121002", "121004", "121006", "121009"]},
    {"city": "Noida", "state": "UP", "tier": 2, "weight": 0.028, "pins": ["201301", "201303", "201304", "201307", "201310"]},
    {"city": "Gurugram", "state": "HR", "tier": 2, "weight": 0.026, "pins": ["122001", "122002", "122009", "122011", "122018"]},
    {"city": "Indore", "state": "MP", "tier": 2, "weight": 0.026, "pins": ["452001", "452003", "452010", "452016"]},
    {"city": "Surat", "state": "GJ", "tier": 2, "weight": 0.026, "pins": ["395001", "395006", "395007", "395009"]},
    {"city": "Patna", "state": "BR", "tier": 2, "weight": 0.024, "pins": ["800001", "800013", "800014", "800020"]},
    {"city": "Bhopal", "state": "MP", "tier": 2, "weight": 0.022, "pins": ["462001", "462003", "462016", "462023"]},
    {"city": "Guwahati", "state": "AS", "tier": 2, "weight": 0.022, "pins": ["781001", "781005", "781014", "781022", "781039"]},
    {"city": "Kochi", "state": "KL", "tier": 2, "weight": 0.022, "pins": ["682001", "682016", "682020", "682024"]},
    {"city": "Nagpur", "state": "MH", "tier": 2, "weight": 0.020, "pins": ["440001", "440010", "440015", "440022"]},
    {"city": "Coimbatore", "state": "TN", "tier": 2, "weight": 0.020, "pins": ["641001", "641004", "641012", "641018"]},
    # Tier 3 / smaller regional towns (weight sum ~0.20)
    {"city": "Begusarai", "state": "BR", "tier": 3, "weight": 0.022, "pins": ["851101", "851112", "851134"]},
    {"city": "Motihari", "state": "BR", "tier": 3, "weight": 0.020, "pins": ["845401", "845415"]},
    {"city": "Tezpur", "state": "AS", "tier": 3, "weight": 0.018, "pins": ["784001", "784028"]},
    {"city": "Jorhat", "state": "AS", "tier": 3, "weight": 0.018, "pins": ["785001", "785006"]},
    {"city": "Silchar", "state": "AS", "tier": 3, "weight": 0.018, "pins": ["788001", "788005"]},
    {"city": "Dibrugarh", "state": "AS", "tier": 3, "weight": 0.016, "pins": ["786001", "786003"]},
    {"city": "Ranchi", "state": "JH", "tier": 3, "weight": 0.022, "pins": ["834001", "834002", "834009"]},
    {"city": "Varanasi", "state": "UP", "tier": 3, "weight": 0.022, "pins": ["221001", "221005", "221010"]},
    {"city": "Mysuru", "state": "KA", "tier": 3, "weight": 0.016, "pins": ["570001", "570009", "570016"]},
    {"city": "Madurai", "state": "TN", "tier": 3, "weight": 0.014, "pins": ["625001", "625016", "625020"]},
    {"city": "Udaipur", "state": "RJ", "tier": 3, "weight": 0.014, "pins": ["313001", "313002", "313004"]},
]

# Synthetic major Indian bank IFSC prefixes (real 4-char bank prefixes; branch digits are synthetic/non-operational).
BANK_CODES = ["SBIN", "HDFC", "ICIC", "BARB", "PUNB", "CNRB", "UBIN", "AXIS", "IDIB", "KKBK", "CBIN", "UCBA", "YESB", "INDB"]
BANK_WEIGHTS = [0.22, 0.14, 0.10, 0.09, 0.09, 0.07, 0.06, 0.06, 0.05, 0.03, 0.03, 0.02, 0.02, 0.02]

UPI_HANDLES = ["okaxis", "okhdfcbank", "okicici", "oksbi", "ybl", "ibl", "paytm"]

FIRST_NAMES_MALE = [
    "Aarav", "Aditya", "Ajay", "Akash", "Alok", "Amit", "Anand", "Aniket", "Anil", "Ankit",
    "Arjun", "Arun", "Ashish", "Ashok", "Atul", "Bikash", "Deepak", "Dev", "Dinesh", "Farhan",
    "Gaurav", "Harish", "Harsh", "Imran", "Jayesh", "Karan", "Karthik", "Kishore", "Krishna",
    "Kunal", "Mahesh", "Manish", "Mayank", "Mohan", "Mohit", "Mukesh", "Nikhil", "Nitin",
    "Pankaj", "Pradeep", "Prakash", "Pranav", "Prashant", "Rahul", "Rajesh", "Rakesh", "Ramesh",
    "Ravi", "Rishabh", "Rohit", "Sachin", "Sagar", "Sandeep", "Sanjay", "Santosh", "Saurabh",
    "Shubham", "Siddharth", "Sohail", "Suman", "Suresh", "Tarun", "Tushar", "Umesh", "Varun",
    "Vikas", "Vikram", "Vinod", "Vishal", "Vivek", "Yash", "Zaid",
]

FIRST_NAMES_FEMALE = [
    "Aarti", "Aditi", "Aishwarya", "Alka", "Ananya", "Anjali", "Ankita", "Aparna", "Archana",
    "Ayesha", "Bhavna", "Deepika", "Divya", "Fatima", "Geeta", "Heena", "Ishita", "Jyoti",
    "Kajal", "Kavita", "Kavya", "Kiran", "Komal", "Lakshmi", "Madhu", "Manisha", "Meena",
    "Meera", "Mitali", "Nandini", "Neha", "Nidhi", "Nikita", "Nisha", "Pallavi", "Payal",
    "Pooja", "Pragya", "Priya", "Priyanka", "Radha", "Rekha", "Ritu", "Riya", "Roshni",
    "Rupali", "Sakshi", "Salma", "Sana", "Sangeeta", "Seema", "Shalini", "Shikha", "Shilpa",
    "Shruti", "Simran", "Sneha", "Sonia", "Sunita", "Swati", "Tanvi", "Usha", "Vandana", "Varsha",
]

# Intentionally common Indian surnames spanning regions (creates realistic background collisions)
LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Singh", "Kumar", "Patel", "Shah", "Mehta", "Joshi", "Yadav",
    "Mishra", "Pandey", "Tiwari", "Dubey", "Shukla", "Agarwal", "Bansal", "Jain", "Goyal",
    "Das", "Ghosh", "Bose", "Sen", "Roy", "Banerjee", "Chatterjee", "Mukherjee", "Dutta",
    "Baruah", "Kalita", "Saikia", "Hazarika", "Gogoi", "Borah", "Deka", "Sarma",
    "Nair", "Menon", "Pillai", "Iyer", "Subramanian", "Reddy", "Rao", "Naidu", "Murthy",
    "Kulkarni", "Deshmukh", "Jadhav", "Pawar", "Chavan", "Shinde", "More", "Gaikwad",
    "Khan", "Ansari", "Shaikh", "Siddiqui", "Patil", "Choudhary", "Thakur", "Rathore", "Saini",
    "Bhatia", "Malhotra", "Kapoor", "Khanna", "Arora", "Sethi", "Chopra", "Sinha", "Prasad",
]

COMMON_NAME_POOL = [
    "Amit Kumar", "Rahul Sharma", "Priya Singh", "Rohit Verma", "Neha Gupta",
    "Suresh Kumar", "Pooja Sharma", "Vikas Yadav", "Deepak Singh", "Anjali Das",
    "Sanjay Patel", "Sunita Devi", "Rajesh Kumar", "Kavita Sharma", "Manish Verma",
    "Aarav Sharma", "Ramesh Yadav", "Meena Kumari", "Arjun Nair", "Suman Das",
]

EMPLOYMENT_TYPES = ["salaried", "self_employed", "gig_worker", "student_freelance"]


@dataclass
class LatentApplicant:
    """Internal applicant profile (latent fields excluded from official applications.csv)."""

    name: str
    gender: str
    age: int
    dob: str
    city: str
    state: str
    city_tier: int
    pin_code: str
    employment_type: str
    monthly_income: int
    amount: int
    ifsc: str
    bank_code: str
    channel: str
    upi_id: str


class SyntheticApplicantGenerator:
    """Deterministic generator for realistic synthetic Indian loan applicants."""

    def __init__(
        self,
        rng: np.random.Generator,
        ref_date: dt.date = dt.date(2026, 12, 1),
        min_amount: int = 1000,
        max_amount: int = 50000,
        amount_step: int = 500,
        common_name_boost: float = 0.12,
    ) -> None:
        self._rng = rng
        self._ref_date = ref_date
        self._min_amount = min_amount
        self._max_amount = max_amount
        self._amount_step = amount_step
        self._common_name_boost = common_name_boost

        w = np.array([c["weight"] for c in CITY_CATALOG], dtype=float)
        self._city_probs = w / w.sum()
        bw = np.array(BANK_WEIGHTS, dtype=float)
        self._bank_probs = bw / bw.sum()

    def sample_city(self, preferred_city: Optional[dict] = None) -> dict:
        if preferred_city is not None:
            return preferred_city
        idx = int(self._rng.choice(len(CITY_CATALOG), p=self._city_probs))
        return CITY_CATALOG[idx]

    def sample_pin_for_city(self, city_info: dict) -> str:
        pins = city_info["pins"]
        return str(pins[int(self._rng.integers(0, len(pins)))])

    def sample_bank_code(self) -> str:
        return str(self._rng.choice(BANK_CODES, p=self._bank_probs))

    def generate_ifsc(self, bank_code: Optional[str] = None) -> Tuple[str, str]:
        """Generate a valid synthetic IFSC matching ^[A-Z]{4}0[A-Z0-9]{6}$ (non-operational)."""
        code = bank_code if bank_code is not None else self.sample_bank_code()
        # Use synthetic high numeric branch space (900000-999999) or mixed digits matching format
        branch = f"{int(self._rng.integers(10000, 999999)):06d}"
        return f"{code}0{branch}", code

    def sample_age(self, low: int = 21, high: int = 60, mode: float = 30.0) -> int:
        # Realistic right-skewed digital-lending borrower age distribution (triangular/beta blend)
        if self._rng.random() < 0.78:
            val = self._rng.triangular(low, mode, min(high, 52))
        else:
            val = self._rng.uniform(low, high)
        return int(np.clip(round(val), 19, 64))

    def dob_from_age(self, age: int) -> str:
        birth_year = self._ref_date.year - age
        month = int(self._rng.integers(1, 13))
        max_day = 28 if month == 2 else (30 if month in (4, 6, 9, 11) else 31)
        day = int(self._rng.integers(1, max_day + 1))
        return dt.date(birth_year, month, day).isoformat()

    def sample_name(
        self,
        surname: Optional[str] = None,
        gender: Optional[str] = None,
        allow_common_pool: bool = True,
    ) -> Tuple[str, str]:
        if allow_common_pool and surname is None and self._rng.random() < self._common_name_boost:
            picked = str(COMMON_NAME_POOL[int(self._rng.integers(0, len(COMMON_NAME_POOL)))])
            g = "F" if picked.split()[0] in FIRST_NAMES_FEMALE else "M"
            return picked, g

        g = gender if gender in ("M", "F") else ("F" if self._rng.random() < 0.36 else "M")
        first_pool = FIRST_NAMES_FEMALE if g == "F" else FIRST_NAMES_MALE
        first = first_pool[int(self._rng.integers(0, len(first_pool)))]
        last = surname if surname is not None else LAST_NAMES[int(self._rng.integers(0, len(LAST_NAMES)))]
        # Occasional middle initial for realism
        if self._rng.random() < 0.04:
            mid = chr(int(self._rng.integers(65, 91)))
            return f"{first} {mid}. {last}", g
        return f"{first} {last}", g

    def sample_employment_and_income(self, age: int, city_tier: int) -> Tuple[str, int]:
        if age <= 23:
            probs = [0.35, 0.12, 0.25, 0.28]
        elif age >= 45:
            probs = [0.52, 0.36, 0.10, 0.02]
        else:
            probs = [0.54, 0.24, 0.18, 0.04]
        emp = str(self._rng.choice(EMPLOYMENT_TYPES, p=probs))

        # Gamma-distributed synthetic monthly income (INR), inspired by Sparkov Gamma amount modeling
        tier_mult = {1: 1.32, 2: 1.00, 3: 0.78}[city_tier]
        emp_shape_scale = {
            "salaried": (4.0, 8200.0),
            "self_employed": (2.6, 11500.0),
            "gig_worker": (3.2, 5800.0),
            "student_freelance": (2.2, 5200.0),
        }
        shape, scale = emp_shape_scale[emp]
        raw_inc = self._rng.gamma(shape, scale * tier_mult)
        inc = int(np.clip(round(raw_inc / 500) * 500, 8000, 180000))
        return emp, inc

    def sample_loan_amount(self, monthly_income: int, boost_factor: float = 1.0) -> int:
        # Micro-personal loan amount correlated with latent income, rounded to natural INR slabs
        ratio = float(self._rng.gamma(2.2, 0.22) * boost_factor)
        raw = monthly_income * ratio
        # Blend with popular fixed-slab consumer loan ticket sizes
        if self._rng.random() < 0.42:
            slabs = np.array([1000, 2000, 3000, 5000, 8000, 10000, 12000, 15000, 20000, 25000, 30000, 40000, 50000])
            idx = int(np.argmin(np.abs(slabs - raw)))
            jitter = int(self._rng.choice([-1, 0, 0, 0, 1]))
            amt = int(slabs[np.clip(idx + jitter, 0, len(slabs) - 1)])
        else:
            amt = int(round(raw / self._amount_step) * self._amount_step)
        return int(np.clip(amt, self._min_amount, self._max_amount))

    def sample_channel(self, city_tier: int, age: int, assisted: bool = False) -> str:
        if assisted:
            return str(self._rng.choice(["android", "web"], p=[0.65, 0.35]))
        if city_tier == 1 and age <= 34:
            probs = [0.68, 0.19, 0.13]
        elif city_tier == 3:
            probs = [0.83, 0.05, 0.12]
        else:
            probs = [0.76, 0.10, 0.14]
        return str(self._rng.choice(["android", "ios", "web"], p=probs))

    def make_upi_id(self, name: str) -> str:
        token = "".join(ch.lower() for ch in name if ch.isalnum())[:12] or "user"
        suffix = int(self._rng.integers(10, 9999))
        handle = UPI_HANDLES[int(self._rng.integers(0, len(UPI_HANDLES)))]
        return f"{token}{suffix}@{handle}"

    def generate(
        self,
        preferred_city: Optional[dict] = None,
        surname: Optional[str] = None,
        age_override: Optional[int] = None,
        bank_override: Optional[str] = None,
        ifsc_override: Optional[str] = None,
        channel_override: Optional[str] = None,
        amount_boost: float = 1.0,
        assisted: bool = False,
        allow_common_pool: bool = True,
    ) -> LatentApplicant:
        city_info = self.sample_city(preferred_city)
        pin = self.sample_pin_for_city(city_info)
        name, gender = self.sample_name(surname=surname, allow_common_pool=allow_common_pool)
        age = age_override if age_override is not None else self.sample_age()
        dob = self.dob_from_age(age)
        emp, inc = self.sample_employment_and_income(age, city_info["tier"])
        amt = self.sample_loan_amount(inc, boost_factor=amount_boost)
        if ifsc_override is not None:
            ifsc, bcode = ifsc_override, ifsc_override[:4]
        else:
            ifsc, bcode = self.generate_ifsc(bank_override)
        ch = channel_override if channel_override is not None else self.sample_channel(city_info["tier"], age, assisted=assisted)
        upi = self.make_upi_id(name)
        return LatentApplicant(
            name=name,
            gender=gender,
            age=age,
            dob=dob,
            city=city_info["city"],
            state=city_info["state"],
            city_tier=city_info["tier"],
            pin_code=pin,
            employment_type=emp,
            monthly_income=inc,
            amount=amt,
            ifsc=ifsc,
            bank_code=bcode,
            channel=ch,
            upi_id=upi,
        )

    def mutate_identity(self, base_name: str, base_dob: str) -> Tuple[str, str]:
        """Subtle synthetic identity perturbation (typos, initial collapse, +/- day shift in DOB)."""
        parts = base_name.split()
        first, last = parts[0], parts[-1]
        style = int(self._rng.integers(0, 5))
        if style == 0 and len(last) > 3:
            # Double final vowel / letter typo
            mutated_name = f"{first} {last}{last[-1]}"
        elif style == 1:
            # Initial + last name
            mutated_name = f"{first[0]}. {last}"
        elif style == 2 and len(first) > 3:
            # Drop one interior vowel/character
            pos = int(self._rng.integers(1, len(first) - 1))
            mutated_name = f"{first[:pos]}{first[pos+1:]} {last}"
        elif style == 3:
            # First name + last initial
            mutated_name = f"{first} {last[0]}"
        else:
            # Transposed adjacent letters in first name
            if len(first) > 3:
                pos = int(self._rng.integers(1, len(first) - 2))
                fl = list(first)
                fl[pos], fl[pos + 1] = fl[pos + 1], fl[pos]
                mutated_name = f"{''.join(fl)} {last}"
            else:
                mutated_name = f"{first} {last}"

        d = dt.date.fromisoformat(base_dob)
        shift = int(self._rng.choice([-2, -1, 0, 1, 2, 30, -30]))
        mutated_dob = (d + dt.timedelta(days=shift)).isoformat()
        return mutated_name, mutated_dob
