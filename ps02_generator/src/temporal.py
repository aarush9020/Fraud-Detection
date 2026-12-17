"""Temporal behavior generator inspired by PaySim hourly rhythms and HoloScope bursts/drops."""
from __future__ import annotations

import datetime as dt
from typing import List

import numpy as np


# Circadian IST application activity weights (hours 0..23).
# Low overnight activity, ramp 08:00-11:00, daytime plateau + evening peak 18:00-21:00.
HOURLY_WEIGHTS_LEGIT = np.array([
    0.012, 0.008, 0.006, 0.005, 0.006, 0.010,
    0.022, 0.036, 0.052, 0.068, 0.072, 0.068,
    0.060, 0.056, 0.058, 0.062, 0.068, 0.074,
    0.078, 0.072, 0.054, 0.032, 0.018, 0.012,
], dtype=float)
HOURLY_WEIGHTS_LEGIT /= HOURLY_WEIGHTS_LEGIT.sum()

# Slightly higher relative weekday volume (Mon=0 .. Sun=6)
WEEKDAY_WEIGHTS = np.array([1.08, 1.06, 1.05, 1.04, 1.05, 0.90, 0.82], dtype=float)


class TemporalGenerator:
    """Generates overlapping realistic ISO timestamps strictly within [start, start + window_days]."""

    def __init__(
        self,
        rng: np.random.Generator,
        start_iso: str = "2026-09-01T00:00:00",
        window_days: int = 89,
        burst_intensity: float = 1.0,
        background_salary_spike_strength: float = 0.28,
    ) -> None:
        self._rng = rng
        self.start_dt = dt.datetime.fromisoformat(start_iso)
        self.window_days = window_days
        # Keep strictly <= window_days so (max - min).days <= 90 always
        self.end_dt = self.start_dt + dt.timedelta(days=window_days, hours=23, minutes=59)
        self.max_seconds = int((self.end_dt - self.start_dt).total_seconds())
        self.burst_intensity = max(0.3, burst_intensity)
        self.salary_spike = background_salary_spike_strength

        # Precompute day probabilities with realistic weekday modulation + early-month benign bump
        day_weights = np.ones(window_days + 1, dtype=float)
        for d in range(window_days + 1):
            cur_date = (self.start_dt + dt.timedelta(days=d)).date()
            day_weights[d] *= WEEKDAY_WEIGHTS[cur_date.weekday()]
            # Benign salary-day / bill-cycle lift around days 1-7 and slight mid-month ripple
            if 1 <= cur_date.day <= 6:
                day_weights[d] *= (1.0 + self.salary_spike)
            elif 14 <= cur_date.day <= 16:
                day_weights[d] *= (1.0 + 0.35 * self.salary_spike)
        self._day_probs = day_weights / day_weights.sum()

        # Also add 2 random benign macro-campaign spikes (e.g., festive loan promo days)
        # so naive spike-only detectors produce false positives without graph topology
        promo_days = self._rng.choice(np.arange(5, window_days - 5), size=2, replace=False)
        for pd_idx in promo_days:
            for offset, mult in [(-1, 1.25), (0, 1.75), (1, 1.30)]:
                if 0 <= pd_idx + offset <= window_days:
                    day_weights[pd_idx + offset] *= mult
        self._day_probs = day_weights / day_weights.sum()
        self.benign_promo_days = [
            (self.start_dt + dt.timedelta(days=int(pd_idx))).date().isoformat()
            for pd_idx in sorted(promo_days)
        ]

    def _clamp_dt(self, candidate: dt.datetime) -> dt.datetime:
        if candidate < self.start_dt:
            return self.start_dt + dt.timedelta(minutes=int(self._rng.integers(5, 180)))
        if candidate > self.end_dt:
            return self.end_dt - dt.timedelta(minutes=int(self._rng.integers(5, 180)))
        return candidate

    def format_ts(self, d: dt.datetime) -> str:
        return self._clamp_dt(d).replace(microsecond=0).isoformat()

    def sample_legit_ts(self) -> dt.datetime:
        day_offset = int(self._rng.choice(self.window_days + 1, p=self._day_probs))
        hour = int(self._rng.choice(24, p=HOURLY_WEIGHTS_LEGIT))
        minute = int(self._rng.integers(0, 60))
        second = int(self._rng.integers(0, 60))
        return self._clamp_dt(
            self.start_dt + dt.timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)
        )

    def sample_staggered_after(
        self,
        anchor: dt.datetime,
        min_hours: float = 0.5,
        max_hours: float = 36.0 * 24.0,
    ) -> dt.datetime:
        # Log-uniform gap mimics honest household/repeat borrower reapplication spacing
        lo, hi = np.log(max(0.1, min_hours)), np.log(max(min_hours + 0.5, max_hours))
        gap_hours = float(np.exp(self._rng.uniform(lo, hi)))
        cand = anchor + dt.timedelta(hours=gap_hours)
        if cand > self.end_dt:
            cand = anchor - dt.timedelta(hours=gap_hours)
        return self._clamp_dt(cand)

    def sample_ring_timestamps(self, size: int, profile: str) -> List[dt.datetime]:
        """Generate HoloScope-inspired temporal schedules with overlapping circadian realism.

        Profiles:
          - short_burst: concentrated burst (approx. 1.5 to 9 hours, stochastic inter-arrival)
          - moderate_cluster: spread across ~1.5 to 5 days following noisy daytime peaks
          - distributed: low-and-slow spread across ~20 to 45 days (hard to spot via spikes)
          - multi_peak: 2-3 separate tight burst waves separated by multi-day quiet drops
        """
        bi = self.burst_intensity
        timestamps: List[dt.datetime] = []

        if profile == "short_burst":
            day_off = int(self._rng.integers(2, self.window_days - 2))
            # Pick realistic daytime/evening anchor most of the time (overlap with legit hours)
            if self._rng.random() < 0.80:
                start_hr = int(self._rng.choice(24, p=HOURLY_WEIGHTS_LEGIT))
            else:
                start_hr = int(self._rng.integers(0, 6))
            anchor = self.start_dt + dt.timedelta(
                days=day_off, hours=start_hr, minutes=int(self._rng.integers(0, 60))
            )
            span_mins = float(self._rng.uniform(90, 520) * bi)
            # Non-uniform clustered arrivals via exponential inter-arrivals rescaled to span
            gaps = self._rng.exponential(scale=1.0, size=size)
            cum = np.cumsum(gaps)
            cum = (cum - cum[0]) / max(1e-6, cum[-1] - cum[0]) * span_mins
            for m in cum:
                jitter = float(self._rng.normal(0, 2.5))
                timestamps.append(self._clamp_dt(anchor + dt.timedelta(minutes=float(m + jitter))))

        elif profile == "moderate_cluster":
            day_off = int(self._rng.integers(2, self.window_days - 7))
            span_days = float(self._rng.uniform(1.8, 5.2) * bi)
            anchor = self.start_dt + dt.timedelta(days=day_off)
            for _ in range(size):
                d = float(self._rng.uniform(0, span_days))
                hr = int(self._rng.choice(24, p=HOURLY_WEIGHTS_LEGIT))
                mn = int(self._rng.integers(0, 60))
                sc = int(self._rng.integers(0, 60))
                timestamps.append(
                    self._clamp_dt(anchor + dt.timedelta(days=int(d), hours=hr, minutes=mn, seconds=sc))
                )

        elif profile == "distributed":
            # Low-and-slow spread: mimics HoloScope's evasion upper-bound observation
            span_days = int(min(self.window_days - 4, round(self._rng.uniform(22, 46) * max(0.7, bi))))
            start_day = int(self._rng.integers(2, max(3, self.window_days - span_days - 1)))
            for _ in range(size):
                d = int(self._rng.integers(0, span_days + 1))
                hr = int(self._rng.choice(24, p=HOURLY_WEIGHTS_LEGIT))
                mn = int(self._rng.integers(0, 60))
                sc = int(self._rng.integers(0, 60))
                timestamps.append(
                    self._clamp_dt(
                        self.start_dt + dt.timedelta(days=start_day + d, hours=hr, minutes=mn, seconds=sc)
                    )
                )

        elif profile == "multi_peak":
            n_peaks = 3 if size >= 24 else 2
            # Space peaks 5-16 days apart with quiet drops between them
            first_day = int(self._rng.integers(2, max(4, self.window_days - 35)))
            peak_days = [first_day]
            for _ in range(n_peaks - 1):
                nxt = peak_days[-1] + int(self._rng.integers(6, 15))
                nxt = min(nxt, self.window_days - 3)
                peak_days.append(nxt)
            peak_assign = self._rng.integers(0, n_peaks, size=size)
            for p_idx in range(n_peaks):
                cnt = int(np.sum(peak_assign == p_idx))
                if cnt == 0:
                    continue
                start_hr = int(self._rng.choice(24, p=HOURLY_WEIGHTS_LEGIT))
                anchor = self.start_dt + dt.timedelta(
                    days=int(peak_days[p_idx]), hours=start_hr, minutes=int(self._rng.integers(0, 60))
                )
                span_mins = float(self._rng.uniform(75, 420) * bi)
                if cnt == 1:
                    timestamps.append(self._clamp_dt(anchor))
                else:
                    gaps = self._rng.exponential(scale=1.0, size=cnt)
                    cum = np.cumsum(gaps)
                    cum = (cum - cum[0]) / max(1e-6, cum[-1] - cum[0]) * span_mins
                    for m in cum:
                        timestamps.append(self._clamp_dt(anchor + dt.timedelta(minutes=float(m))))
        else:
            raise ValueError(f"Unknown temporal profile: {profile}")

        timestamps.sort()
        return timestamps
