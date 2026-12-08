"""Run the complete credit default research pipeline."""
import argparse
import json
import hashlib
from pathlib import Path

import joblib
import pandas as pd

from credit_risk.calibration import calibrate
from credit_risk.diagnostics import curve_data
from credit_risk.data import FEATURES, ID, TARGET, feature_summary, load_data, profile_summary
from credit_risk.model import SEED, evaluate, feature_effects, fit_final
from credit_risk.report import render_report

ROOT = Path(__file__).resolve().parent


def run(data_dir: Path, output: Path, kind: str = "ordinal"):
    train, unlabelled = load_data(data_dir)
    X, y = train[FEATURES], train[TARGET].to_numpy(dtype=int)
    profiles, features = profile_summary(train), feature_summary(train)
    metrics = {
        "model": kind, "seed": SEED, "outer_folds": 5, "inner_folds": 4,
        "data": {"labelled": len(train), "unlabelled": len(unlabelled),
                 "defaults": int(y.sum()), "default_rate": float(y.mean()),
                 "distinct_profiles": len(profiles),
                 "labelled_sha256": hashlib.sha256((data_dir / "train.csv").read_bytes()).hexdigest(),
                 "unlabelled_sha256": hashlib.sha256((data_dir / "unlabelled.csv").read_bytes()).hexdigest()},
        "validation": {},
    }
    validation_frames = []
    for name, grouped in [("row", False), ("group", True)]:
        metrics["validation"][name], predictions = evaluate(X, y, kind, grouped)
        predictions.insert(0, ID, train[ID].to_numpy())
        predictions.insert(1, "validation_scheme", name)
        validation_frames.append(predictions)
        metrics["validation"][name]["curves"] = curve_data(predictions)
    model, threshold, calibrator = fit_final(X, y, kind)
    metrics["final_threshold"] = threshold
    scores = model.predict_proba(unlabelled[FEATURES])[:, 1]
    predictions = pd.DataFrame({ID: unlabelled[ID], "risk_score": scores, "estimated_probability": calibrate(calibrator, scores), "predicted_default": (scores >= threshold).astype(int)})
    effects = feature_effects(model, kind)
    output.mkdir(parents=True, exist_ok=True)
    profiles.to_csv(output / "profile_summary.csv", index=False)
    features.to_csv(output / "feature_summary.csv", index=False)
    effects.to_csv(output / "feature_effects.csv", index=False)
    pd.concat(validation_frames, ignore_index=True).to_csv(output / "validation_predictions.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    joblib.dump({"pipeline": model, "calibrator": calibrator, "threshold": threshold, "features": FEATURES, "model": kind}, output / "model.joblib")
    render_report(output / "report.html", metrics, profiles, features, effects)
    for name, validation in metrics["validation"].items():
        print(f'{name}: F1={validation["pooled"]["f1"]:.3f}, ROC AUC={validation["pooled"]["roc_auc"]:.3f}')
    for name, validation in metrics["validation"].items():
        m = validation["pooled"]
        print(f'{kind} / {name}: Brier raw={m["brier_raw"]:.4f}, calibrated={m["brier_calibrated"]:.4f}, reference={m["brier_reference"]:.4f}; log loss calibrated={m["log_loss_calibrated"]:.4f}')
    print(f"Wrote research outputs to {output.resolve()}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--model", choices=["ordinal", "categorical", "topology"], default="ordinal")
    args = parser.parse_args()
    run(args.data, args.output, args.model)


if __name__ == "__main__":
    main()
