import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.applicant import IFSC_HOME_PIN


class LeakAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.apps = pd.read_csv("testcases/applications.csv", dtype=str, keep_default_na=False)
        cls.labels = pd.read_csv("testcases/labels.csv", dtype=str, keep_default_na=False)
        cls.is_f = cls.apps["application_id"].isin(set(cls.labels["application_id"])).to_numpy()
        cls.ts = pd.to_datetime(cls.apps["ts"])
        cls.amt = cls.apps["amount"].astype(float)

    def test_one_ifsc_per_payout_account(self):
        self.assertEqual(int(self.apps.groupby("payout_account_hash")["ifsc"].nunique().max()), 1)

    def test_honest_ifsc_pin_mismatch_exists(self):
        mismatch = self.apps["ifsc"].map(IFSC_HOME_PIN) != self.apps["pin_code"]
        self.assertGreater(int(mismatch[~self.is_f].sum()), 50)

    def test_no_zero_seconds_artefact(self):
        sec0_f = float((self.ts[self.is_f].dt.second == 0).mean())
        self.assertLess(sec0_f, 0.08)

    def test_mixed_amount_rounding(self):
        r500_f = float((self.amt[self.is_f] % 500 == 0).mean())
        r500_l = float((self.amt[~self.is_f] % 500 == 0).mean())
        self.assertLess(abs(r500_f - r500_l), 0.12)
        self.assertLess(r500_l, 0.95)

    def test_sdmetrics_nongraph_classifier_near_random(self):
        X = np.column_stack([
            self.amt.values,
            (self.amt.values % 500 == 0).astype(float),
            2026 - pd.to_datetime(self.apps["dob"]).dt.year.values,
            self.ts.dt.hour.values,
            self.ts.dt.dayofweek.values,
            (self.ts.dt.second == 0).astype(float),
            (self.apps["channel"] == "android").astype(float),
            (self.apps["channel"] == "web").astype(float),
        ])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
        auc = float(np.mean(cross_val_score(clf, X, self.is_f.astype(int), cv=cv, scoring="roc_auc")))
        self.assertLess(auc, 0.62)


if __name__ == "__main__":
    unittest.main()
