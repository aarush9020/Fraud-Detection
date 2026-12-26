"""Synthetic Tier 2-4 Indian applicant generator (self-contained, non-operational identifiers).

Produces realistic latent demographic profiles (age, city, state, city_tier, employment_type,
monthly_income) that drive correlated schema-valid observables (name, dob, pin_code, ifsc,
amount, channel). Every synthetic IFSC is bound to a single home PIN code, with a ~5% honest
domestic-migration rate so IFSC/PIN mismatch is not a fraud-only giveaway.

Compliance (RBI Digital Lending Directions, 2025 & Google Play Personal Loans Policy):
Never generates contacts, call logs, SMS, Aadhaar, PAN, or real customer identifiers.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# Tier 2-4 Indian cities and towns (no Tier-1 metros) with real 6-digit Indian PIN codes.
CITY_CATALOG: List[dict] = [
    # Tier 2 cities (~0.42 weight)
    {"city": "Jaipur", "state": "RJ", "tier": 2, "weight": 0.042, "pins": ["302012", "302017", "302020", "302021"]},
    {"city": "Lucknow", "state": "UP", "tier": 2, "weight": 0.042, "pins": ["226010", "226012", "226016", "226022"]},
    {"city": "Indore", "state": "MP", "tier": 2, "weight": 0.038, "pins": ["452001", "452003", "452010", "452016"]},
    {"city": "Surat", "state": "GJ", "tier": 2, "weight": 0.038, "pins": ["395001", "395006", "395007", "395009"]},
    {"city": "Patna", "state": "BR", "tier": 2, "weight": 0.036, "pins": ["800001", "800013", "800014", "800020"]},
    {"city": "Bhopal", "state": "MP", "tier": 2, "weight": 0.034, "pins": ["462001", "462003", "462016", "462023"]},
    {"city": "Guwahati", "state": "AS", "tier": 2, "weight": 0.034, "pins": ["781001", "781005", "781014", "781039"]},
    {"city": "Kochi", "state": "KL", "tier": 2, "weight": 0.034, "pins": ["682001", "682016", "682020", "682024"]},
    {"city": "Nagpur", "state": "MH", "tier": 2, "weight": 0.032, "pins": ["440001", "440010", "440015", "440022"]},
    {"city": "Coimbatore", "state": "TN", "tier": 2, "weight": 0.032, "pins": ["641001", "641004", "641012", "641018"]},
    {"city": "Visakhapatnam", "state": "AP", "tier": 2, "weight": 0.030, "pins": ["530001", "530016", "530020"]},
    {"city": "Vadodara", "state": "GJ", "tier": 2, "weight": 0.028, "pins": ["390001", "390007", "390011"]},
    # Tier 3 district centers (~0.36 weight)
    {"city": "Nashik", "state": "MH", "tier": 3, "weight": 0.030, "pins": ["422001", "422005", "422009"]},
    {"city": "Varanasi", "state": "UP", "tier": 3, "weight": 0.030, "pins": ["221001", "221005", "221010"]},
    {"city": "Ranchi", "state": "JH", "tier": 3, "weight": 0.030, "pins": ["834001", "834002", "834009"]},
    {"city": "Mysuru", "state": "KA", "tier": 3, "weight": 0.028, "pins": ["570001", "570009", "570016"]},
    {"city": "Madurai", "state": "TN", "tier": 3, "weight": 0.028, "pins": ["625001", "625016", "625020"]},
    {"city": "Udaipur", "state": "RJ", "tier": 3, "weight": 0.028, "pins": ["313001", "313002", "313004"]},
    {"city": "Dehradun", "state": "UK", "tier": 3, "weight": 0.026, "pins": ["248001", "248006", "248009"]},
    {"city": "Rajkot", "state": "GJ", "tier": 3, "weight": 0.026, "pins": ["360001", "360005", "360007"]},
    {"city": "Warangal", "state": "TS", "tier": 3, "weight": 0.026, "pins": ["506001", "506002", "506009"]},
    {"city": "Cuttack", "state": "OD", "tier": 3, "weight": 0.026, "pins": ["753001", "753004", "753012"]},
    {"city": "Gorakhpur", "state": "UP", "tier": 3, "weight": 0.028, "pins": ["273001", "273004", "273010"]},
    {"city": "Jalandhar", "state": "PB", "tier": 3, "weight": 0.026, "pins": ["144001", "144004", "144008"]},
    {"city": "Tiruchirappalli", "state": "TN", "tier": 3, "weight": 0.028, "pins": ["620001", "620008", "620018"]},
    # Tier 4 smaller regional towns (~0.22 weight)
    {"city": "Begusarai", "state": "BR", "tier": 4, "weight": 0.026, "pins": ["851101", "851112", "851134"]},
    {"city": "Motihari", "state": "BR", "tier": 4, "weight": 0.024, "pins": ["845401", "845415"]},
    {"city": "Tezpur", "state": "AS", "tier": 4, "weight": 0.022, "pins": ["784001", "784028"]},
    {"city": "Jorhat", "state": "AS", "tier": 4, "weight": 0.022, "pins": ["785001", "785006"]},
    {"city": "Silchar", "state": "AS", "tier": 4, "weight": 0.022, "pins": ["788001", "788005"]},
    {"city": "Dibrugarh", "state": "AS", "tier": 4, "weight": 0.022, "pins": ["786001", "786003"]},
    {"city": "Deoghar", "state": "JH", "tier": 4, "weight": 0.022, "pins": ["814101", "814112"]},
    {"city": "Akola", "state": "MH", "tier": 4, "weight": 0.020, "pins": ["444001", "444004"]},
    {"city": "Hisar", "state": "HR", "tier": 4, "weight": 0.020, "pins": ["125001", "125005"]},
    {"city": "Kakinada", "state": "AP", "tier": 4, "weight": 0.020, "pins": ["533001", "533003"]},
]

BANK_CODES = ["SBIN", "HDFC", "ICIC", "BARB", "PUNB", "CNRB", "UBIN", "AXIS", "IDIB", "KKBK", "CBIN", "UCBA", "MAHB", "IOBA"]
BANK_WEIGHTS = [0.22, 0.13, 0.09, 0.09, 0.09, 0.07, 0.06, 0.06, 0.05, 0.03, 0.03, 0.03, 0.03, 0.02]

# Deterministic PIN-bound synthetic IFSC catalog: each IFSC belongs to exactly ONE home PIN.
IFSC_BY_PIN: Dict[str, List[str]] = {}
IFSC_HOME_PIN: Dict[str, str] = {}
_branch_counter = 100001
for _c in CITY_CATALOG:
    for _pin in _c["pins"]:
        IFSC_BY_PIN[_pin] = []
        for _b in BANK_CODES[:6]:
            _code = f"{_b}0{_branch_counter:06d}"
            IFSC_BY_PIN[_pin].append(_code)
            IFSC_HOME_PIN[_code] = _pin
            _branch_counter += 1
ALL_PINS = list(IFSC_BY_PIN.keys())

UPI_HANDLES = ["okaxis", "okhdfcbank", "okicici", "oksbi", "ybl", "ibl", "paytm"]

FIRST_NAMES_MALE = [
    "Aarav", "Aditya", "Ajay", "Akash", "Alok", "Amit", "Amol", "Anand", "Aniket", "Anil",
    "Ankit", "Anup", "Aravind", "Arjun", "Arun", "Ashish", "Ashok", "Atul", "Babul", "Bikash",
    "Chandan", "Deepak", "Dev", "Dheeraj", "Dinesh", "Dipak", "Farhan", "Ganesh", "Gaurav",
    "Girish", "Harish", "Harsh", "Hemant", "Imran", "Jayesh", "Jitendra", "Kamlesh", "Karan",
    "Karthik", "Kishore", "Krishna", "Kunal", "Lalit", "Lokesh", "Mahesh", "Manish", "Manoj",
    "Mayank", "Mohan", "Mohit", "Mukesh", "Naresh", "Naveen", "Nikhil", "Nitin", "Omkar",
    "Pankaj", "Pawan", "Pradeep", "Pradip", "Prakash", "Pranav", "Prashant", "Praveen", "Rahul",
    "Rajesh", "Rakesh", "Ramesh", "Ravi", "Rishabh", "Rohit", "Sachin", "Sagar", "Sandeep",
    "Sanjay", "Santosh", "Saurabh", "Shailesh", "Shubham", "Siddharth", "Sohail", "Srinivas",
    "Subrata", "Suman", "Sunil", "Suresh", "Tapas", "Tarun", "Tushar", "Umesh", "Varun",
    "Venkat", "Vignesh", "Vikas", "Vikram", "Vinod", "Vipin", "Bipin", "Vishal", "Vivek", "Yash", "Zaid",
]

FIRST_NAMES_FEMALE = [
    "Aarti", "Aditi", "Aishwarya", "Alka", "Ananya", "Anjali", "Ankita", "Aparna", "Archana",
    "Asha", "Ayesha", "Barnali", "Bhavna", "Chitra", "Deepika", "Divya", "Fatima", "Geeta",
    "Heena", "Indira", "Ishita", "Jhumur", "Jigna", "Jyoti", "Kajal", "Kalpana", "Kavita",
    "Kavya", "Keerthi", "Kiran", "Komal", "Lakshmi", "Madhu", "Mamta", "Manisha", "Meena",
    "Meenakshi", "Meera", "Mitali", "Mousumi", "Nandini", "Neelam", "Neha", "Nidhi", "Nikita",
    "Nisha", "Padma", "Pallavi", "Papiya", "Payal", "Pooja", "Pragya", "Pratibha", "Priya",
    "Priyanka", "Radha", "Rajni", "Rekha", "Revathi", "Ritu", "Riya", "Roshni", "Rupal",
    "Rupali", "Sakshi", "Salma", "Sana", "Sangeeta", "Sarita", "Seema", "Shalini", "Shikha",
    "Shilpa", "Shruti", "Shweta", "Simran", "Sneha", "Soma", "Sonia", "Sujatha", "Sunita",
    "Swati", "Tanvi", "Usha", "Vaishali", "Vandana", "Varsha", "Vidya", "Yamini",
]

LAST_NAMES = [
    "Sharma", "Sarma", "Verma", "Gupta", "Singh", "Kumar", "Patel", "Shah", "Mehta", "Joshi",
    "Yadav", "Mishra", "Pandey", "Tiwari", "Dubey", "Shukla", "Agarwal", "Bansal", "Jain",
    "Goyal", "Rastogi", "Srivastava", "Tripathi", "Rawat", "Bhardwaj", "Chauhan", "Tomar",
    "Das", "Ghosh", "Bose", "Sen", "Roy", "Banerjee", "Chatterjee", "Mukherjee", "Dutta",
    "Sarkar", "Mondal", "Mandal", "Mahato", "Chakraborty", "Baruah", "Kalita", "Saikia",
    "Hazarika", "Gogoi", "Borah", "Bora", "Deka", "Nair", "Menon", "Pillai", "Iyer",
    "Subramanian", "Krishnan", "Reddy", "Rao", "Naidu", "Murthy", "Babu", "Varma", "Shetty",
    "Gowda", "Kamat", "Hegde", "Kulkarni", "Deshmukh", "Jadhav", "Pawar", "Chavan", "Shinde",
    "More", "Gaikwad", "Patil", "Kamble", "Gokhale", "Desai", "Bhatt", "Choksi", "Solanki",
    "Khan", "Ansari", "Shaikh", "Siddiqui", "Choudhary", "Thakur", "Rathore", "Saini",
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
    """Deterministic generator for realistic synthetic Tier 2-4 Indian loan applicants."""

    def __init__(
        self,
        rng: np.random.Generator,
        ref_date: dt.date = dt.date(2026, 12, 1),
        min_amount: int = 1000,
        max_amount: int = 50000,
        amount_step: int = 500,
        common_name_boost: float = 0.08,
        honest_ifsc_migration_prob: float = 0.05,
    ) -> None:
        self._rng = rng
        self._ref_date = ref_date
        self._min_amount = min_amount
        self._max_amount = max_amount
        self._amount_step = amount_step
        self._common_name_boost = common_name_boost
        self._migration_prob = honest_ifsc_migration_prob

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

    def generate_ifsc_for_pin(self, pin_code: str, allow_migration: bool = True) -> Tuple[str, str]:
        """Return a PIN-bound synthetic IFSC (with ~5% honest domestic migration to another PIN)."""
        target_pin = pin_code
        if allow_migration and self._rng.random() < self._migration_prob:
            target_pin = str(ALL_PINS[int(self._rng.integers(0, len(ALL_PINS)))])
        pool = IFSC_BY_PIN.get(target_pin, IFSC_BY_PIN[ALL_PINS[0]])
        code = str(pool[int(self._rng.integers(0, len(pool)))])
        return code, code[:4]

    def generate_ifsc(self, bank_code: Optional[str] = None) -> Tuple[str, str]:
        """Fallback IFSC sampler bound to a random Tier 2-4 PIN."""
        pin = str(ALL_PINS[int(self._rng.integers(0, len(ALL_PINS)))])
        return self.generate_ifsc_for_pin(pin, allow_migration=False)

    def sample_age(self, low: int = 21, high: int = 60, mode: float = 30.0) -> int:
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
        tier_mult = {2: 1.05, 3: 0.88, 4: 0.74}.get(city_tier, 0.90)
        emp_shape_scale = {
            "salaried": (4.0, 8200.0),
            "self_employed": (2.6, 11500.0),
            "gig_worker": (3.2, 5800.0),
            "student_freelance": (2.2, 5200.0),
        }
        shape, scale = emp_shape_scale[emp]
        raw_inc = self._rng.gamma(shape, scale * tier_mult)
        inc = int(np.clip(round(raw_inc / 500) * 500, 8000, 160000))
        return emp, inc

    def sample_loan_amount(self, monthly_income: int, boost_factor: float = 1.0) -> int:
        """Mixed rounding (65% mult of 500, 25% mult of 100, 10% exact rupee) — identical for honest & fraud."""
        ratio = float(self._rng.gamma(2.2, 0.22) * boost_factor)
        raw = float(np.clip(monthly_income * ratio, self._min_amount, self._max_amount))
        u = self._rng.random()
        if u < 0.65:
            amt = int(round(raw / 500.0) * 500)
        elif u < 0.90:
            amt = int(round(raw / 100.0) * 100)
        else:
            amt = int(round(raw))
        return int(np.clip(amt, self._min_amount, self._max_amount))

    def sample_channel(self, city_tier: int, age: int, assisted: bool = False) -> str:
        if assisted:
            return "web"
        if city_tier == 2 and age <= 34:
            probs = [0.74, 0.14, 0.12]
        elif city_tier == 4:
            probs = [0.85, 0.04, 0.11]
        else:
            probs = [0.79, 0.09, 0.12]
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
        pin_override: Optional[str] = None,
        allow_migration: bool = True,
    ) -> LatentApplicant:
        city_info = self.sample_city(preferred_city)
        pin = pin_override if pin_override is not None else self.sample_pin_for_city(city_info)
        name, gender = self.sample_name(surname=surname, allow_common_pool=allow_common_pool)
        age = age_override if age_override is not None else self.sample_age()
        dob = self.dob_from_age(age)
        emp, inc = self.sample_employment_and_income(age, city_info["tier"])
        amt = self.sample_loan_amount(inc, boost_factor=amount_boost)
        if ifsc_override is not None:
            ifsc, bcode = ifsc_override, ifsc_override[:4]
        else:
            ifsc, bcode = self.generate_ifsc_for_pin(pin, allow_migration=allow_migration)
        ch = channel_override if channel_override is not None else self.sample_channel(city_info["tier"], age, assisted=assisted)
        upi = self.make_upi_id(name)
        return LatentApplicant(
            name=name, gender=gender, age=age, dob=dob,
            city=city_info["city"], state=city_info["state"], city_tier=city_info["tier"],
            pin_code=pin, employment_type=emp, monthly_income=inc,
            amount=amt, ifsc=ifsc, bank_code=bcode, channel=ch, upi_id=upi,
        )

    def mutate_identity(self, base_name: str, base_dob: str) -> Tuple[str, str]:
        parts = base_name.split()
        first, last = parts[0], parts[-1]
        style = int(self._rng.integers(0, 5))
        if style == 0 and len(last) > 3:
            mutated_name = f"{first} {last}{last[-1]}"
        elif style == 1:
            mutated_name = f"{first[0]}. {last}"
        elif style == 2 and len(first) > 3:
            pos = int(self._rng.integers(1, len(first) - 1))
            mutated_name = f"{first[:pos]}{first[pos+1:]} {last}"
        elif style == 3:
            mutated_name = f"{first} {last[0]}"
        else:
            if len(first) > 3:
                pos = int(self._rng.integers(1, len(first) - 2))
                fl = list(first)
                fl[pos], fl[pos + 1] = fl[pos + 1], fl[pos]
                mutated_name = f"{''.join(fl)} {last}"
            else:
                mutated_name = f"{first} {last}"

        d = dt.date.fromisoformat(base_dob)
        shift = int(self._rng.choice([-2, -1, 0, 1, 2]))
        mutated_dob = (d + dt.timedelta(days=shift)).isoformat()
        return mutated_name, mutated_dob
