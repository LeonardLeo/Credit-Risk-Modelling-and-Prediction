"""Matched-fold feature sensitivity and descriptive category analysis."""
import argparse
from html import escape
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .data import FEATURES, ID, TARGET, load_data, profile_groups
from .model import make_model


def align_predictions(train, predictions, scheme):
    rows = predictions.loc[predictions.validation_scheme == scheme].copy()
    if len(rows) != len(train) or not rows[ID].is_unique or set(rows[ID]) != set(train[ID]):
        raise ValueError("Validation identifiers do not match the labelled data.")
    rows = rows.set_index(ID).loc[train[ID]].reset_index()
    if not np.array_equal(rows.observed_default.to_numpy(), train[TARGET].to_numpy()):
        raise ValueError("Validation outcomes do not match the labelled data.")
    if set(rows.fold) != set(range(1, 6)):
        raise ValueError("Expected five outer folds.")
    for name in ("risk_score", "estimated_probability"):
        if not rows[name].between(0, 1).all():
            raise ValueError(f"Invalid {name}.")
    if scheme == "group":
        groups = profile_groups(train)
        if pd.DataFrame({"group": groups, "fold": rows.fold}).groupby("group").fold.nunique().max() != 1:
            raise ValueError("A profile appears in multiple grouped folds.")
    return rows


def category_statistics(train, aligned, scheme):
    frame = train[FEATURES + [TARGET]].reset_index(drop=True).copy()
    frame["estimate"] = aligned.estimated_probability.to_numpy()
    frame["flagged"] = aligned.predicted_default.to_numpy()
    result = []
    for feature in FEATURES:
        for level, subset in frame.groupby(feature, sort=True):
            n = len(subset)
            observed = float(subset[TARGET].mean())
            estimated = float(subset.estimate.mean())
            result.append({"scheme": scheme, "feature": feature, "category": level, "records": n,
                           "defaults": int(subset[TARGET].sum()), "observed_rate": observed,
                           "mean_estimate": estimated, "estimate_minus_observed": estimated-observed,
                           "flagged_rate": float(subset.flagged.mean())})
    return pd.DataFrame(result)


def ablation(train, aligned, scheme, omit=FEATURES):
    """Retrain ordinal models without one feature, preserving outer fold membership."""
    X = train[FEATURES]
    y = train[TARGET].to_numpy(dtype=int)
    fold_ids = aligned.fold.to_numpy()
    rows = []
    with threadpool_limits(limits=1):
        for fold in sorted(set(fold_ids)):
            tr, va = np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)
            full = make_model("ordinal").fit(X.iloc[tr], y[tr])
            raw = full.predict_proba(X.iloc[va])[:, 1]
            # Reconstruct the original fit before trusting the matched comparisons.
            np.testing.assert_allclose(raw, aligned.risk_score.to_numpy()[va], rtol=1e-5, atol=1e-6)
            full_auc = roc_auc_score(y[va], raw)
            for feature in omit:
                subset = [c for c in FEATURES if c != feature]
                reduced = make_model("ordinal", subset).fit(X.iloc[tr], y[tr])
                scores = reduced.predict_proba(X.iloc[va])[:, 1]
                reduced_auc = roc_auc_score(y[va], scores)
                rows.append({"scheme": scheme, "fold": int(fold), "feature": feature,
                             "records": len(va), "full_auc": full_auc, "reduced_auc": reduced_auc,
                             "auc_change": full_auc - reduced_auc})
    return pd.DataFrame(rows)


def summarise_ablation(folds):
    return folds.groupby(["scheme", "feature"], as_index=False).agg(
        mean_auc_change=("auc_change", "mean"), minimum=("auc_change", "min"),
        maximum=("auc_change", "max"), positive_folds=("auc_change", lambda x: int((x > 0).sum())),
        folds=("fold", "size")).sort_values(["scheme", "mean_auc_change"], ascending=[True, False])


def report(path, summary, categories):
    def e(value):
        return escape(str(value), quote=True)

    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>' + "".join(
            f'<th scope="col">{e(h)}</th>' for h in headers) + "</tr></thead><tbody>" + "".join(
            "<tr>" + "".join(f"<td>{e(v)}</td>" for v in row) + "</tr>" for row in rows) + "</tbody></table></div>"

    scale = max(.005, float(summary[["minimum", "maximum"]].abs().max().max()))
    sections = []
    for scheme, title in [("row", "Recurring profiles"), ("group", "Unseen profiles")]:
        subset = summary.loc[summary.scheme == scheme]
        lines = []
        for row in subset.itertuples():
            pos = 50 + 46 * row.mean_auc_change / scale
            left, width = min(50, pos), abs(pos - 50)
            color = "#365e80" if row.mean_auc_change >= 0 else "#ac7040"
            lines.append(f'<div class="ablation-row"><span>{e(row.feature)}</span><div class="track" aria-hidden="true"><i style="left:{left:.3f}%;width:{width:.3f}%;background:{color}"></i></div><b>{row.mean_auc_change:+.4f}</b></div>')
        rows = [[r.feature, f"{r.mean_auc_change:+.4f}", f"{r.minimum:+.4f}", f"{r.maximum:+.4f}", f"{r.positive_folds}/{r.folds}"] for r in subset.itertuples()]
        breakdown = []
        for feature in FEATURES:
            category = categories.loc[(categories.scheme == scheme) & (categories.feature == feature)]
            breakdown.append(f'<details><summary>{e(feature)}</summary>' + table(
                ["Category", "Records", "Observed", "Estimated", "Difference", "Flagged"],
                [[r.category, r.records, f"{r.observed_rate:.1%}", f"{r.mean_estimate:.1%}",
                  f"{100*r.estimate_minus_observed:+.1f} pp", f"{r.flagged_rate:.1%}"] for r in category.itertuples()]) + "</details>")
        sections.append(f'<section id="{scheme}"><h2>{title}</h2><h3>Change in ROC AUC when a characteristic is removed</h3><p>Positive values mean the full model performed better; negative values mean removing the characteristic helped. The common chart scale is ±{scale:.4f} AUC.</p><div class="ablation">{"".join(lines)}</div><details><summary>Fold variation and direction</summary>{table(["Characteristic","Mean change","Minimum","Maximum","Positive folds"],rows)}</details><h3>Observed and estimated rates by category</h3><p>These are descriptive held-out results, not fairness tests or causal estimates.</p>{"".join(breakdown)}</section>')
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Credit risk | Feature sensitivity</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;font:15px/1.6 system-ui,sans-serif;background:#f3f1ec;color:#222b3a}}main{{max-width:1100px;margin:auto;padding:30px 24px 60px}}header{{border-top:7px solid #243b55;padding-top:24px}}h1{{font:normal clamp(32px,6vw,56px) Georgia,serif;margin:12px 0}}h2{{font-size:24px}}h3{{font-size:17px}}p{{max-width:85ch}}a{{color:#355e86}}nav{{display:flex;flex-wrap:wrap;gap:16px}}section{{background:#fff;border:1px solid #d8d5ce;margin:20px 0;padding:24px}}.ablation-row{{display:grid;grid-template-columns:minmax(140px,230px) minmax(0,1fr) 72px;gap:12px;align-items:center;margin:10px 0}}.ablation-row b{{text-align:right;font-variant-numeric:tabular-nums}}.track{{height:15px;background:#e9edf1;position:relative}}.track:after{{content:"";position:absolute;left:50%;height:100%;border-left:1px solid #536070}}.track i{{position:absolute;height:100%}}details{{border-top:1px solid #d8d5ce;padding:12px 0}}summary{{cursor:pointer;font-weight:600}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:8px;text-align:left;border-bottom:1px solid #d8d5ce}}th{{background:#e9edf1}}footer{{border-top:1px solid #d8d5ce;padding-top:16px}}@media(max-width:620px){{main{{padding:18px 12px}}section{{padding:14px}}.ablation-row{{grid-template-columns:minmax(0,1fr) 72px;gap:4px}}.ablation-row span{{grid-column:1/-1}}.ablation-row .track{{grid-column:1}}}}
</style></head><body><main><header><nav aria-label="Report navigation"><a href="report.html">Main report</a><a href="#row">Recurring profiles</a><a href="#group">Unseen profiles</a></nav><h1>Feature sensitivity</h1><p>Ordinal logistic regression, retrained on identical outer folds with one characteristic removed at a time. The fold average and range describe sensitivity to each omission without using the held-out labels to fit either model.</p></header>{"".join(sections)}<footer>Correlated characteristics may substitute for one another. These changes do not demonstrate causal effects, and fold ranges are not confidence intervals. Research and education only.</footer></main></body></html>"""
    path.write_text(html, encoding="utf-8")


def run(data_dir, output):
    train, _ = load_data(data_dir)
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    if metrics["model"] != "ordinal" or metrics["data"]["labelled_sha256"] != hashlib.sha256((data_dir / "train.csv").read_bytes()).hexdigest():
        raise ValueError("Run the matching ordinal pipeline first.")
    predictions = pd.read_csv(output / "validation_predictions.csv")
    fold_results, category_results = [], []
    for scheme in ("row", "group"):
        aligned = align_predictions(train, predictions, scheme)
        fold_results.append(ablation(train, aligned, scheme))
        category_results.append(category_statistics(train, aligned, scheme))
    folds = pd.concat(fold_results, ignore_index=True)
    categories = pd.concat(category_results, ignore_index=True)
    summary = summarise_ablation(folds)
    folds.to_csv(output / "feature_ablation_folds.csv", index=False)
    summary.to_csv(output / "feature_ablation_summary.csv", index=False)
    categories.to_csv(output / "category_diagnostics.csv", index=False)
    report(output / "interpretation.html", summary, categories)
    for scheme in ("row", "group"):
        print(f"Feature sensitivity ({scheme}): {len(summary[summary.scheme == scheme])} characteristics, five folds each")
        print(summary[summary.scheme == scheme].head(5).to_string(index=False))
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, default=root / "outputs")
    args = parser.parse_args()
    run(args.data, args.output)
