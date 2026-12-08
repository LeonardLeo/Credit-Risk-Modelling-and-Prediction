"""Investigate whether reporting-related fields drive the observed discrimination."""
import argparse
import hashlib
import json
from pathlib import Path
from html import escape

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

from .calibration import calibrate, fit_calibrator, probability_metrics
from .data import FEATURES, ID, TARGET, load_data, profile_groups
from .interpretation import align_predictions
from .model import SEED, make_model, splits

REPORTING = ["Income Reporting Profile", "Delinquency Reporting Profile",
             "Loan Reporting Profile", "Score Anomaly Profile"]
FINANCIAL = [name for name in FEATURES if name not in REPORTING]
VARIANTS = {"financial": FINANCIAL, "reporting": REPORTING}


def subset_predictions(train, aligned, scheme, features):
    """Use the original full-profile outer groups for every feature subset."""
    X, y = train[FEATURES], train[TARGET].to_numpy(dtype=int)
    outer = aligned.fold.to_numpy()
    groups = profile_groups(train) if scheme == "group" else None
    scores, probabilities = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for fold in range(1, 6):
        tr, va = np.flatnonzero(outer != fold), np.flatnonzero(outer == fold)
        inner_groups = None if groups is None else groups[tr]
        inner = np.full(len(tr), np.nan)
        for i, j in splits(X.iloc[tr], y[tr], inner_groups, 4, SEED + fold):
            model = make_model("ordinal", features).fit(X.iloc[tr[i]], y[tr[i]])
            inner[j] = model.predict_proba(X.iloc[tr[j]])[:, 1]
        if not np.isfinite(inner).all():
            raise RuntimeError("Incomplete inner predictions.")
        calibrator = fit_calibrator(inner, y[tr])
        model = make_model("ordinal", features).fit(X.iloc[tr], y[tr])
        scores[va] = model.predict_proba(X.iloc[va])[:, 1]
        probabilities[va] = calibrate(calibrator, scores[va])
    if not np.isfinite(scores).all() or not np.isfinite(probabilities).all():
        raise RuntimeError("Incomplete outer predictions.")
    return scores, probabilities


def paired_profile_resampling(y, groups, full_scores, other_scores, full_prob, other_prob,
                              draws=1000, seed=2026):
    """Resample complete profiles, holding fitted predictions fixed.

    The percentile ranges describe conditional sample-composition sensitivity.
    They do not include model refitting uncertainty or external distribution shift.
    Positive values favour the full model for both metrics.
    """
    y, groups = np.asarray(y), np.asarray(groups)
    scores = [np.asarray(x) for x in (full_scores, other_scores, full_prob, other_prob)]
    if draws < 10 or any(x.shape != y.shape for x in [groups, *scores]):
        raise ValueError("Aligned arrays and at least ten resamples are required.")
    if not all(np.isfinite(x).all() for x in scores):
        raise ValueError("Predictions must be finite.")
    _, group_index = np.unique(groups, return_inverse=True)
    n_groups = int(group_index.max()) + 1
    rng = np.random.default_rng(seed)
    differences = []
    loss_difference = (y - scores[3]) ** 2 - (y - scores[2]) ** 2
    for _ in range(draws):
        weights = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)[group_index]
        if weights[y == 1].sum() == 0 or weights[y == 0].sum() == 0:
            continue
        auc = roc_auc_score(y, scores[0], sample_weight=weights) - roc_auc_score(y, scores[1], sample_weight=weights)
        brier = np.average(loss_difference, weights=weights)
        differences.append((auc, brier))
    if len(differences) < .95 * draws:
        raise ValueError("Too many single-outcome resamples.")
    limits = np.percentile(np.asarray(differences), [2.5, 97.5], axis=0)
    return {"auc_low": float(limits[0, 0]), "auc_high": float(limits[1, 0]),
            "brier_low": float(limits[0, 1]), "brier_high": float(limits[1, 1]),
            "valid_draws": len(differences), "profiles": n_groups}


def analyse(train, predictions, draws=1000):
    y, groups = train[TARGET].to_numpy(dtype=int), profile_groups(train)
    rows, intervals = [], []
    with threadpool_limits(limits=1):
        for scheme in ("row", "group"):
            aligned = align_predictions(train, predictions, scheme)
            full_s, full_p = aligned.risk_score.to_numpy(), aligned.estimated_probability.to_numpy()
            reference = aligned.reference_probability.to_numpy()
            variants = {"full": (full_s, full_p)}
            for name, features in VARIANTS.items():
                variants[name] = subset_predictions(train, aligned, scheme, features)
            for name, (scores, probs) in variants.items():
                rows.append({"scheme": scheme, "variant": name,
                             "features": len(FEATURES if name == "full" else VARIANTS[name]),
                             "roc_auc": float(roc_auc_score(y, scores)),
                             "average_precision": float(average_precision_score(y, scores)),
                             **probability_metrics(y, scores, probs, reference)})
                if name != "full":
                    intervals.append({"scheme": scheme, "comparison": name,
                                      "auc_difference": float(roc_auc_score(y, full_s) - roc_auc_score(y, scores)),
                                      "brier_difference": float(np.mean((y-probs)**2 - (y-full_p)**2)),
                                      **paired_profile_resampling(y, groups, full_s, scores, full_p, probs, draws=draws)})
    return pd.DataFrame(rows), pd.DataFrame(intervals)


def render(path, results, intervals):
    names = {"full": "All characteristics", "financial": "Financial and borrower characteristics",
             "reporting": "Reporting characteristics only"}
    body = []
    for scheme, title in [("row", "Recurring profile population"), ("group", "Unseen profile stress test")]:
        subset = results.loc[results.scheme == scheme]
        rows = "".join(f'<tr><th scope="row">{names[r.variant]}</th><td>{r.features}</td><td>{r.roc_auc:.4f}</td><td>{r.average_precision:.4f}</td><td>{r.brier_calibrated:.4f}</td><td>{r.brier_reference:.4f}</td></tr>' for r in subset.itertuples())
        comparison = "".join(f'<tr><th scope="row">{names[r.comparison]}</th><td>{r.auc_difference:+.4f}</td><td>[{r.auc_low:+.4f}, {r.auc_high:+.4f}]</td><td>{r.brier_difference:+.4f}</td><td>[{r.brier_low:+.4f}, {r.brier_high:+.4f}]</td><td>{r.valid_draws:,}</td></tr>' for r in intervals.loc[intervals.scheme == scheme].itertuples())
        bars = "".join(f'<div class="bar-row"><span>{names[r.variant]}</span><div class="track"><i style="width:{100*r.roc_auc:.3f}%"></i></div><b>{r.roc_auc:.3f}</b></div>' for r in subset.itertuples())
        body.append(f'<section id="{scheme}"><h2>{title}</h2><h3>ROC AUC by feature group</h3>{bars}<p>ROC AUC is a ranking measure; 0.5 represents no discrimination. Lower Brier scores indicate better probability estimates.</p><div class="scroll"><table><thead><tr><th>Model input</th><th>Features</th><th>ROC AUC</th><th>Average precision</th><th>Calibrated Brier</th><th>Reference Brier</th></tr></thead><tbody>{rows}</tbody></table></div><h3>Paired profile resampling</h3><p>Differences compare the full model with each reduced variant. Positive values favour the full model. Ranges are the 2.5th and 97.5th percentiles from resampling whole profiles while holding predictions fixed.</p><div class="scroll"><table><thead><tr><th>Reduced variant</th><th>AUC difference</th><th>Resampling range</th><th>Brier improvement</th><th>Resampling range</th><th>Draws</th></tr></thead><tbody>{comparison}</tbody></table></div></section>')
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Credit risk | Reporting sensitivity</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f1ec;color:#222b3a;font:15px/1.65 system-ui,sans-serif}}main{{max-width:1120px;margin:auto;padding:32px 24px 60px}}header{{border-top:7px solid #243b55;padding-top:24px}}h1{{font:normal clamp(32px,6vw,56px) Georgia,serif;margin:12px 0}}h2{{font-size:25px}}h3{{font-size:17px}}a{{color:#355e86}}nav{{display:flex;flex-wrap:wrap;gap:16px}}p{{max-width:85ch}}section{{background:#fff;border:1px solid #d8d5ce;padding:24px;margin:20px 0}}.groups{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}.groups div{{border-top:3px solid #a46b37;background:#fff;padding:16px}}.bar-row{{display:grid;grid-template-columns:minmax(170px,290px) minmax(0,1fr) 55px;gap:12px;align-items:center;margin:12px 0}}.track{{height:14px;background:#e7e9ed;position:relative}}.track:after{{content:"";position:absolute;left:50%;height:100%;border-left:1px dashed #243b55}}.track i{{display:block;height:100%;background:#466887}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #d8d5ce}}thead th{{background:#e9edf1}}footer{{border-top:1px solid #d8d5ce;padding-top:16px}}@media(max-width:680px){{main{{padding:18px 12px}}section{{padding:14px}}.groups{{grid-template-columns:1fr}}.bar-row{{grid-template-columns:minmax(0,1fr) 55px;gap:4px}}.bar-row span{{grid-column:1/-1}}}}
</style></head><body><main><header><nav aria-label="Report navigation"><a href="index.html">Research workspace</a><a href="interpretation.html">Feature sensitivity</a><a href="#row">Recurring profiles</a><a href="#group">Unseen profiles</a></nav><h1>Reporting sensitivity</h1><p>How much of the apparent predictive information is related to the way financial records were collected and processed? Compare the same model family and matched outer folds, changing only the available characteristics.</p></header><div class="groups"><div><h2>10 financial and borrower characteristics</h2><p>{escape(", ".join(FINANCIAL))}</p></div><div><h2>4 reporting characteristics</h2><p>{escape(", ".join(REPORTING))}</p></div></div>{"".join(body)}<section><h2>Interpretation boundaries</h2><p>The original grouping used covariates before splitting. Reporting patterns may relate to missingness, data processing or outcome timing. This analysis cannot establish whether the information would be available before a real lending decision. Even the financial-only subset contains grouped features and is not an independently validated lending model.</p><p>Resampling ranges do not include model refitting uncertainty. They are not external confidence intervals or significance tests. Correlation between the two feature groups may obscure their individual effects.</p></section><footer>Research and education only. No operational lending use.</footer></main></body></html>"""
    path.write_text(html, encoding="utf-8")


def run(data_dir, output, draws=1000):
    train, _ = load_data(data_dir)
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    if metrics["model"] != "ordinal" or metrics["data"]["labelled_sha256"] != hashlib.sha256((data_dir / "train.csv").read_bytes()).hexdigest():
        raise ValueError("Run the matching ordinal pipeline first.")
    predictions = pd.read_csv(output / "validation_predictions.csv")
    results, intervals = analyse(train, predictions, draws)
    results.to_csv(output / "reporting_sensitivity.csv", index=False)
    intervals.to_csv(output / "reporting_resampling.csv", index=False)
    render(output / "robustness.html", results, intervals)
    print(results[["scheme","variant","features","roc_auc","average_precision","brier_calibrated","brier_reference"]].to_string(index=False))
    print(intervals.to_string(index=False))
    return results, intervals


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, default=root / "outputs")
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    run(args.data, args.output, args.draws)
