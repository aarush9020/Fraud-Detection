"""Tests for the V5 timing rules: burst rings, honest households and tightened ring merging."""
import unittest

from src.detector import score_applications


def app(i, ts, name, dob, pin, device, sim, payout, ifsc="SBIN0000001", channel="android"):
    return {
        "application_id": f"T{i:03d}", "ts": ts, "name": name, "dob": dob, "pin_code": pin,
        "device_id": device, "sim_hash": sim, "payout_account_hash": payout, "ifsc": ifsc,
        "amount": "10000", "channel": channel,
    }


def background(n=40):
    return [app(500 + k, f"2026-09-{1 + k % 28:02d}T1{k % 10}:00:00", f"Person{k} Other{k}",
                f"19{60 + k % 30}-0{1 + k % 9}-1{k % 9}", f"5{k:05d}"[:6], f"bgd{k}", f"bgs{k}", f"bgp{k}")
            for k in range(n)]


class V5RuleTests(unittest.TestCase):
    def test_one_phone_burst_across_pins_is_a_ring(self):
        """Organiser-sample pattern: 3 different people, one phone, three PINs, 22 minutes."""
        rows = background() + [
            app(1, "2026-11-10T08:00:00", "Bikash Ghosh", "1972-03-04", "845401", "DEV", "s1", "p1", channel="web"),
            app(2, "2026-11-10T08:11:00", "Meena Khan", "2001-10-23", "851101", "DEV", "s2", "p2", channel="ios"),
            app(3, "2026-11-10T08:22:00", "Sanjay Patel", "1988-03-15", "788001", "DEV", "s3", "p3"),
        ]
        _, rings = score_applications(rows)
        ring_ids = {rings[i] for i in range(len(rows) - 3, len(rows))}
        self.assertEqual(len(ring_ids), 1)
        self.assertNotEqual(ring_ids.pop(), "")

    def test_household_spread_over_days_is_not_a_ring(self):
        """Four relatives, one surname, one shared phone, own SIMs, applying days apart."""
        rows = background() + [
            app(1, "2026-09-03T18:27:34", "Fatima Saikia", "1968-10-01", "751001", "HH", "s1", "p1"),
            app(2, "2026-09-06T21:56:46", "Ramesh Saikia", "2004-03-28", "751001", "HH", "s2", "p2"),
            app(3, "2026-09-07T12:06:38", "Bikash Saikia", "1985-08-28", "751001", "HH", "s3", "p3"),
            app(4, "2026-09-10T13:25:28", "Dipak Saikia", "1981-06-21", "751001", "HH", "s4", "p4"),
        ]
        _, rings = score_applications(rows)
        self.assertTrue(all(r == "" for r in rings[-4:]))

    def test_same_identity_typos_on_one_phone_still_a_ring(self):
        """A device farm re-using one identity with typo'd names must not pass as a household."""
        rows = background() + [
            app(1, "2026-10-01T02:00:00", "Rohan Sharma", "1990-05-05", "226010", "FARM", "s1", "p1"),
            app(2, "2026-10-01T02:20:00", "R. Sharma", "1990-05-06", "226010", "FARM", "s2", "p2"),
            app(3, "2026-10-01T02:40:00", "Rohann Sharma", "1990-05-05", "226010", "FARM", "s3", "p3"),
            app(4, "2026-10-01T03:05:00", "Rohan Sharm", "1990-05-07", "226010", "FARM", "s4", "p4"),
        ]
        _, rings = score_applications(rows)
        self.assertNotEqual(rings[-1], "")
        self.assertEqual(len(set(rings[-4:])), 1)


if __name__ == "__main__":
    unittest.main()
