import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from credit_risk.data import FEATURES, ID, TARGET, load_data, profile_groups, profile_summary, validate
from credit_risk.figures import profile_distribution_svg
from credit_risk.model import diagnostics, make_model, select_threshold, splits
from train import run

DATA = Path(__file__).resolve().parents[1] / "data"


class CreditRiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.unlabelled = load_data(DATA)

    def test_source_totals(self):
        self.assertEqual(len(self.train), 6750)
        self.assertEqual(len(self.unlabelled), 750)
        self.assertEqual(int(self.train[TARGET].sum()), 1902)
        self.assertEqual(len(profile_summary(self.train)), 88)

    def test_profile_distribution_figure(self):
        svg = profile_distribution_svg(profile_summary(self.train))
        self.assertEqual(svg.count("<circle "), 88)
        self.assertIn("88 of 88 profiles contain both outcomes", svg)
        self.assertIn("28.18%", svg)

    def test_schema_rejects_missing_feature(self):
        with self.assertRaises(ValueError):
            validate(self.train.drop(columns=FEATURES[0]), True)

    def test_schema_rejects_unknown_category(self):
        frame = self.train.copy()
        frame.loc[0, FEATURES[0]] = "unexpected"
        with self.assertRaises(ValueError):
            validate(frame, True)

    def test_schema_rejects_duplicate_id(self):
        frame = self.train.copy()
        frame.loc[0, ID] = frame.loc[1, ID]
        with self.assertRaises(ValueError):
            validate(frame, True)

    def test_schema_rejects_target_in_unlabelled(self):
        with self.assertRaises(ValueError):
            validate(self.unlabelled.assign(**{TARGET: 0}), False)

    def test_group_folds_do_not_overlap(self):
        X = self.train[FEATURES]
        y = self.train[TARGET].to_numpy()
        groups = profile_groups(X)
        seen = []
        for tr, va in splits(X, y, groups, 5, 42):
            self.assertFalse(set(groups[tr]) & set(groups[va]))
            seen.extend(va)
            for a, b in splits(X.iloc[tr], y[tr], groups[tr], 4, 42):
                self.assertFalse(set(groups[tr][a]) & set(groups[tr][b]))
        self.assertEqual(sorted(seen), list(range(len(X))))

    def test_threshold_and_metrics(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([.1, .2, .8, .9])
        threshold = select_threshold(y, scores)
        result = diagnostics(y, scores, scores >= threshold)
        self.assertEqual(result["f1"], 1)
        self.assertEqual(result["tn"], 2)
        self.assertEqual(result["tp"], 2)
        with self.assertRaises(ValueError):
            select_threshold(y, np.array([.1, .2, np.nan, .9]))

    def test_categorical_model(self):
        model = make_model("categorical").fit(self.train[FEATURES], self.train[TARGET])
        scores = model.predict_proba(self.unlabelled[FEATURES])[:, 1]
        self.assertTrue(np.isfinite(scores).all())

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            metrics = run(DATA, output)
            saved = json.loads((output / "metrics.json").read_text())
            self.assertEqual(saved, metrics)
            pred = pd.read_csv(output / "predictions.csv")
            self.assertEqual(pred[ID].tolist(), self.unlabelled[ID].tolist())
            self.assertTrue(pred.risk_score.between(0, 1).all())
            self.assertTrue(set(pred.predicted_default) <= {0, 1})
            val = pd.read_csv(output / "validation_predictions.csv")
            for name in ["row", "group"]:
                rows = val[val.validation_scheme == name]
                self.assertEqual(len(rows), len(self.train))
                self.assertEqual(set(rows[ID]), set(self.train[ID]))
                self.assertTrue(rows[ID].is_unique)
                self.assertTrue((rows.predicted_default == (rows.risk_score >= rows.threshold)).all())
                m = metrics["validation"][name]["pooled"]
                self.assertEqual(sum(m[k] for k in ["tn", "fp", "fn", "tp"]), len(self.train))
            artifact = joblib.load(output / "model.joblib")
            reproduced = artifact["pipeline"].predict_proba(self.unlabelled[FEATURES])[:, 1]
            np.testing.assert_allclose(reproduced, pred.risk_score)
            self.assertIn("Unseen profile stress test", (output / "report.html").read_text())

    @unittest.skipUnless(importlib.util.find_spec("ripser"), "optional topology dependency not installed")
    def test_topology_reference_and_features(self):
        from research.topology import LocalTopology
        points = np.array([[0,0], [0,0], [0,1], [1,0], [1,1]], dtype=float)
        transformer = LocalTopology(neighbors=4).fit(points)
        self.assertEqual(len(transformer.reference_), 4)
        result = transformer.transform(np.array([[.5,.5], [2,2]]))
        self.assertEqual(result.shape, (2,8))
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(len(transformer.reference_), 4)


if __name__ == "__main__":
    unittest.main()
