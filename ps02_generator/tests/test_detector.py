import unittest
from src.detector import score_applications
from src.graph_builder import build_graph


def row(app_id, device, sim, payout):
    return {
        "application_id": app_id, "ts": "2026-09-01T10:00:00",
        "name": "Test User", "dob": "1998-01-01", "pin_code": "110001",
        "device_id": device, "sim_hash": sim,
        "payout_account_hash": payout, "ifsc": "TEST0000001",
        "amount": "10000", "channel": "web",
    }


class DetectorTests(unittest.TestCase):
    def test_empty_input(self):
        scores, rings = score_applications([])
        self.assertEqual(scores, [])
        self.assertEqual(rings, [])

    def test_shared_entity_creates_graph_edge(self):
        rows = [row("A", "D1", "S1", "P1"), row("B", "D1", "S2", "P2")]
        graph, features = build_graph(rows)
        self.assertTrue(graph.has_edge(0, 1))
        self.assertEqual(features[0]["shared_device_degree"], 1)

    def test_detector_output_bounds_and_lengths(self):
        rows = [row("A", "D1", "S1", "P1"), row("B", "D1", "S2", "P2"),
                row("C", "D1", "S3", "P3"), row("D", "D4", "S4", "P4")]
        scores, rings = score_applications(rows)
        self.assertEqual(len(scores), len(rows))
        self.assertEqual(len(rings), len(rows))
        self.assertTrue(all(0.0 <= x <= 1.0 for x in scores))

    def test_detector_is_deterministic(self):
        rows = [row("A", "D1", "S1", "P1"), row("B", "D1", "S2", "P2"),
                row("C", "D2", "S3", "P3")]
        self.assertEqual(score_applications(rows), score_applications(rows))


if __name__ == "__main__":
    unittest.main()
