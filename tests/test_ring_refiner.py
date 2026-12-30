"""Tests for ring-membership refinement: service sessions, pod stitching and score invariance."""
import unittest

from src.detector import score_applications
from src.detector_v5_baseline import score_applications as baseline
from src.ring_refiner import RingPolicy
from tests.test_v5_rules import app, background


def kiosk(channel="web", hour=10, pins=("505001",) * 5):
    return [app(k, f"2026-09-20T{hour:02d}:{k * 11:02d}:00", f"{first} {last}", f"19{70 + 3 * k}-02-11", pins[k],
                "KIOSK", f"ks{k}", f"kp{k}", channel=channel)
            for k, (first, last) in enumerate([("Asha", "Rao"), ("Vikram", "Das"), ("Neha", "Gill"),
                                               ("Imran", "Shah"), ("Pooja", "Nair")])]


def sim_pods(second_pod_day=12, second_pin="273010"):
    rows = []
    for pod, (day, pin) in enumerate([(11, "273010"), (second_pod_day, second_pin)]):
        for k in range(3):
            rows.append(app(100 + 10 * pod + k, f"2026-10-{day:02d}T1{k}:00:00",
                            f"Name{pod}{k}x Sur{pod}{k}y", f"19{65 + 7 * k + pod}-0{k + 1}-15", pin,
                            f"pd{pod}{k}", f"podsim{pod}", f"pp{pod}{k}", ifsc=f"PUNB000{pod}{k:03d}"))
    return rows


def ring_ids_of(rows, n, **kwargs):
    _, rings = score_applications(rows, **kwargs)
    return rings[-n:]


class ServiceSessionTests(unittest.TestCase):
    def test_web_kiosk_session_is_not_a_ring(self):
        rows = background() + kiosk()
        self.assertNotEqual(baseline(rows)[1][-1], "", "fixture must reproduce the old false ring")
        self.assertEqual(set(ring_ids_of(rows, 5)), {""})

    def test_night_session_stays_a_ring(self):
        self.assertNotIn("", ring_ids_of(background() + kiosk(hour=2), 5))

    def test_android_phone_shared_by_strangers_stays_a_ring(self):
        self.assertNotIn("", ring_ids_of(background() + kiosk(channel="android"), 5))

    def test_mixed_pins_stay_a_ring(self):
        pins = ("505001", "505001", "110001", "600001", "505001")
        self.assertNotIn("", ring_ids_of(background() + kiosk(pins=pins), 5))

    def test_filter_can_be_switched_off(self):
        rings = ring_ids_of(background() + kiosk(), 5, policy=RingPolicy(service_session_filter=False))
        self.assertNotIn("", rings)


class PodStitchingTests(unittest.TestCase):
    def test_sibling_pods_become_one_ring(self):
        rings = ring_ids_of(background() + sim_pods(), 6)
        self.assertEqual(len(set(rings)), 1)
        self.assertNotEqual(rings[0], "")

    def test_distant_pods_stay_separate(self):
        self.assertEqual(len(set(ring_ids_of(background() + sim_pods(second_pod_day=25), 6))), 2)

    def test_pods_with_no_common_pin_or_branch_stay_separate(self):
        self.assertEqual(len(set(ring_ids_of(background() + sim_pods(second_pin="600001"), 6))), 2)


def one_sim(days=("09-05", "09-30", "10-25", "11-19"), surnames=("Rao", "Das", "Gill", "Shah"),
            devices=("r0", "r1", "r2", "r3")):
    firsts = ["Asha", "Vikram", "Neha", "Imran"]
    return [app(200 + k, f"2026-{day}T1{k}:00:00", f"{firsts[k]} {surnames[k]}", f"19{68 + 6 * k}-03-09",
                f"{300001 + 1000 * k}", devices[k], "REUSED", f"rp{k}")
            for k, day in enumerate(days)]


class ReissuedSimTests(unittest.TestCase):
    def assert_ring(self, **changes):
        self.assertNotIn("", ring_ids_of(background() + one_sim(**changes), 4))

    def test_reissued_sim_is_not_a_ring(self):
        rows = background() + one_sim()
        self.assertNotIn("", baseline(rows)[1][-4:], "fixture must reproduce the old false ring")
        self.assertEqual(set(ring_ids_of(rows, 4)), {""})

    def test_quick_reuse_stays_a_ring(self):
        self.assert_ring(days=("09-05", "09-09", "09-13", "09-17"))

    def test_shared_device_stays_a_ring(self):
        self.assert_ring(devices=("r0", "r0", "r2", "r3"))

    def test_reused_surname_stays_a_ring(self):
        self.assert_ring(surnames=("Rao", "Rao", "Gill", "Shah"))


class FamilyPhoneTests(unittest.TestCase):
    def relatives(self, births):
        names = ["Asha", "Vikram", "Neha", "Imran"]
        return [app(300 + k, f"2026-09-20T18:{10 * k:02d}:00", f"{names[k]} Saikia", births[k], "751001",
                    "FAMILY", f"fs{k}", f"fp{k}") for k in range(4)]

    def test_relatives_on_one_evening_are_not_a_ring(self):
        rows = background() + self.relatives(["1968-10-01", "2004-03-28", "1985-08-28", "1981-06-21"])
        self.assertNotIn("", baseline(rows)[1][-4:], "fixture must reproduce the old false ring")
        self.assertEqual(set(ring_ids_of(rows, 4)), {""})

    def test_one_identity_with_typos_stays_a_ring(self):
        rows = self.relatives(["1990-05-05", "1990-05-06", "1990-05-05", "1990-05-07"])
        for row, name in zip(rows, ["Rohan Saikia", "R. Saikia", "Rohann Saikia", "Rohan Saikia"]):
            row["name"] = name
        self.assertNotIn("", ring_ids_of(background() + rows, 4))


class NewEvidenceTests(unittest.TestCase):
    PEOPLE = ["Asha Rao", "Vikram Das", "Neha Gill", "Imran Shah", "Pooja Nair", "Kiran Bose", "Sunil Jain",
              "Geeta Roy", "Tarun Sen", "Lata Pal", "Omkar Naik", "Zoya Khan"]

    def test_rotating_device_pool_is_one_ring(self):
        rows = [app(400 + k, f"2026-09-{20 + k // 6:02d}T{9 + k % 6:02d}:15:00", self.PEOPLE[k],
                    f"19{60 + 3 * k}-04-1{k % 9}", "505001", f"pool{k // 3}", f"ds{k}", f"dp{k}",
                    ifsc=f"SBIN0{k:06d}") for k in range(12)]
        rings = ring_ids_of(background() + rows, 12)
        self.assertNotIn("", rings)
        self.assertEqual(len(set(rings)), 1)

    def test_two_shared_phones_in_one_pin_are_not_joined(self):
        rows = [app(400 + k, f"2026-09-{20 + k // 3:02d}T{9 + 4 * (k % 3):02d}:15:00", self.PEOPLE[k],
                    f"19{60 + 3 * k}-04-1{k % 9}", "505001", f"pool{k // 3}", f"ds{k}", f"dp{k}",
                    ifsc=f"SBIN0{k:06d}") for k in range(6)]
        rings = [r for r in ring_ids_of(background() + rows, 6) if r]
        self.assertTrue(all(rings.count(r) <= 3 for r in rings))

    def test_identity_reused_from_changing_pins_is_a_ring(self):
        names = ["Rohan Sharma", "R. Sharma", "Rohann Sharma", "Rohan Sharm", "Rohan Sharma"]
        rows = [app(430 + k, f"2026-09-20T1{k}:00:00", names[k], f"1990-05-0{5 + k % 2}", f"{400001 + 1000 * k}",
                    f"cd{k}", f"cs{k}", f"cp{k}", ifsc=f"SBIN0{k:06d}") for k in range(5)]
        rings = ring_ids_of(background() + rows, 5)
        self.assertNotIn("", rings)
        self.assertEqual(len(set(rings)), 1)

    def test_burst_at_one_branch_is_a_ring_but_a_busy_branch_is_not(self):
        def burst(ifsc):
            return [app(450 + k, f"2026-09-20T10:{7 * k:02d}:00", self.PEOPLE[k], f"19{60 + 3 * k}-04-1{k % 9}",
                        f"{500001 + 1000 * k}", f"bd{k}", f"bs{k}", f"bp{k}", ifsc=ifsc) for k in range(8)]
        self.assertNotIn("", ring_ids_of(background() + burst("UTIB0777777"), 8))
        busy = [app(600 + k, f"2026-09-{1 + k // 24 % 28:02d}T{k % 24:02d}:30:00", f"Person{k} Other{k}",
                    f"19{50 + k % 50}-0{1 + k % 9}-1{k % 9}", f"{600000 + k}", f"vd{k}", f"vs{k}", f"vp{k}",
                    ifsc="HDFC0000001") for k in range(600)]
        self.assertEqual(set(score_applications(busy)[1]), {""})

    def test_names_in_devanagari_do_not_look_like_one_family(self):
        names = ["\u0930\u094b\u0939\u0928 \u0936\u0930\u094d\u092e\u093e", "\u0938\u0940\u0924\u093e \u0926\u093e\u0938",
                 "\u0905\u0928\u093f\u0932 \u0930\u093e\u0935", "\u0917\u0940\u0924\u093e \u091c\u0948\u0928"]
        rows = [app(470 + k, f"2026-09-{10 + 3 * k}T1{k}:00:00", names[k], f"19{60 + 7 * k}-04-11", "505001",
                    f"xd{k}", f"xs{k}", "MULE") for k in range(4)]
        self.assertNotIn("", ring_ids_of(background() + rows, 4))


class ScoreInvarianceTests(unittest.TestCase):
    def test_ring_rules_never_change_fraud_scores(self):
        rows = background() + kiosk() + sim_pods() + one_sim()
        everything_off = RingPolicy(service_session_filter=False, reissued_sim_filter=False,
                                    family_phone_filter=False, stitch_sibling_pods=False)
        self.assertEqual(score_applications(rows)[0], score_applications(rows, everything_off)[0])


if __name__ == "__main__":
    unittest.main()
