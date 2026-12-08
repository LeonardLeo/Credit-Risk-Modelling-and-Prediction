import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from credit_risk.calibration import calibrate, fit_calibrator, probability_metrics
from credit_risk.diagnostics import reliability, curve_data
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

    def test_probability_calibration_and_reference(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        raw = np.array([.1, .2, .3, .6, .7, .9])
        calibrated = calibrate(fit_calibrator(raw, y), raw)
        self.assertTrue(((calibrated >= 0) & (calibrated <= 1)).all())
        self.assertTrue((np.diff(calibrated) > 0).all())
        m = probability_metrics(y, raw, calibrated, np.full(len(y), .5))
        self.assertAlmostEqual(m["brier_reference"], .25)
        self.assertEqual(sum(b["records"] for b in reliability(y, calibrated)), len(y))
        with self.assertRaises(ValueError):
            calibrate(fit_calibrator(raw, y), np.array([np.nan]))

    def test_threshold_endpoints_and_histogram(self):
        frame = pd.DataFrame({"observed_default": [0, 0, 1, 1],
                              "risk_score": [.1, .2, .8, .9],
                              "estimated_probability": [.15, .25, .75, .85]})
        curves = curve_data(frame)
        self.assertEqual(len(curves["thresholds"]), 101)
        self.assertEqual(curves["thresholds"][0]["flagged"], 1)
        self.assertEqual(curves["thresholds"][-1]["flagged"], 0)
        self.assertAlmostEqual(sum(curves["score_histogram"]["default"]), 1)
        self.assertAlmostEqual(sum(curves["score_histogram"]["non_default"]), 1)

    def test_feature_subset_validation(self):
        model = make_model("ordinal", FEATURES[:-1]).fit(self.train[FEATURES], self.train[TARGET])
        self.assertEqual(model.named_steps["classifier"].coef_.shape[1], len(FEATURES) - 1)
        with self.assertRaises(ValueError):
            make_model("ordinal", [])
        with self.assertRaises(ValueError):
            make_model("ordinal", ["Id"])

    def test_interpretation_alignment_and_summary(self):
        from credit_risk.interpretation import align_predictions, category_statistics, summarise_ablation
        y = self.train[TARGET].to_numpy()
        pred = pd.DataFrame({ID: self.train[ID], "validation_scheme": "row",
                             "observed_default": y, "fold": np.arange(len(y)) % 5 + 1,
                             "risk_score": .5, "estimated_probability": .28, "predicted_default": 1})
        aligned = align_predictions(self.train, pred.sample(frac=1, random_state=42), "row")
        self.assertEqual(aligned[ID].tolist(), self.train[ID].tolist())
        stats = category_statistics(self.train, aligned, "row")
        self.assertTrue((stats.groupby("feature").records.sum() == len(y)).all())
        self.assertTrue((stats.groupby("feature").defaults.sum() == y.sum()).all())
        with self.assertRaises(ValueError):
            align_predictions(self.train, pred.iloc[:-1], "row")
        folds = pd.DataFrame({"scheme": ["row"] * 2, "feature": ["x"] * 2,
                              "fold": [1, 2], "auc_change": [.02, -.01]})
        summary = summarise_ablation(folds).iloc[0]
        self.assertAlmostEqual(summary.mean_auc_change, .005)
        self.assertEqual(summary.positive_folds, 1)

    def test_reporting_feature_partition_and_resampling(self):
        from credit_risk.robustness import FINANCIAL, REPORTING, paired_profile_resampling
        self.assertEqual(len(FINANCIAL), 10)
        self.assertEqual(len(REPORTING), 4)
        self.assertFalse(set(FINANCIAL) & set(REPORTING))
        self.assertEqual(set(FINANCIAL) | set(REPORTING), set(FEATURES))
        y = np.array([0, 1, 0, 1, 0, 1])
        groups = np.array([0, 0, 1, 1, 2, 2])
        scores = np.array([.1, .7, .3, .8, .2, .9])
        result = paired_profile_resampling(y, groups, scores, scores, scores, scores, draws=20)
        self.assertEqual(result["valid_draws"], 20)
        self.assertEqual(result["profiles"], 3)
        for name in ("auc_low", "auc_high", "brier_low", "brier_high"):
            self.assertAlmostEqual(result[name], 0)
        self.assertEqual(result, paired_profile_resampling(y, groups, scores, scores, scores, scores, draws=20))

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
            self.assertTrue(pred.estimated_probability.between(0, 1).all())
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
                self.assertAlmostEqual(m["brier_calibrated"], float(((rows.estimated_probability - rows.observed_default) ** 2).mean()))
                self.assertAlmostEqual(m["brier_reference"], float(((rows.reference_probability - rows.observed_default) ** 2).mean()))
                self.assertTrue(rows.estimated_probability.between(0, 1).all())
            artifact = joblib.load(output / "model.joblib")
            reproduced = artifact["pipeline"].predict_proba(self.unlabelled[FEATURES])[:, 1]
            np.testing.assert_allclose(reproduced, pred.risk_score)
            np.testing.assert_allclose(calibrate(artifact["calibrator"], reproduced), pred.estimated_probability)
            html = (output / "report.html").read_text()
            self.assertIn("Unseen profile stress test", html)
            self.assertIn("Probability reliability", html)
            self.assertEqual(html.count("data-explorer>"), 2)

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
