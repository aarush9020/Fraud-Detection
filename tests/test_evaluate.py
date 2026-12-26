import unittest
from evaluate import ring_metrics, roc_recall_at_fpr


class EvaluationTests(unittest.TestCase):
    def test_roc_recall_perfect_ranking(self):
        y = [True, True, False, False]
        scores = [0.9, 0.8, 0.2, 0.1]
        self.assertAlmostEqual(roc_recall_at_fpr(y, scores, 0.02), 1.0)

    def test_ring_matching_exact(self):
        truth = {"a": "T1", "b": "T1", "c": "T2", "d": "T2"}
        pred = {"a": "P1", "b": "P1", "c": "P2", "d": "P2"}
        precision, recall, predicted, actual, matched = ring_metrics(truth, pred)
        self.assertEqual((precision, recall, predicted, actual, matched), (1.0, 1.0, 2, 2, 2))

    def test_no_predicted_rings(self):
        truth = {"a": "T1", "b": "T1"}
        pred = {"a": "", "b": ""}
        precision, recall, *_ = ring_metrics(truth, pred)
        self.assertEqual(precision, 0.0)
        self.assertEqual(recall, 0.0)


if __name__ == "__main__":
    unittest.main()
