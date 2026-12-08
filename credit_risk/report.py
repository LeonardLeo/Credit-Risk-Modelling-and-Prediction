"""Generate a portable, accessible analytical report from actual run outputs."""
from html import escape
from pathlib import Path

from .figures import profile_distribution_svg
from .charts import diagnostic_panels, EXPLORER_SCRIPT


def render_report(path: Path, metrics, profiles, features, effects):
    def pct(value):
        return f"{value:.1%}"

    def table(headers, rows):
        return "<div class='scroll'><table><thead><tr>" + "".join(
            f"<th scope='col'>{escape(str(h))}</th>" for h in headers
        ) + "</tr></thead><tbody>" + "".join(
            "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows
        ) + "</tbody></table></div>"

    def bars(items):
        return "".join(f"<div class='barrow'><span>{escape(label)}</span>"
                       f"<div class='track' aria-hidden='true'><i style='width:{100*value:.3f}%'></i></div>"
                       f"<b>{pct(value)}</b></div>" for label, value in items)

    total = metrics["data"]["labelled"]
    rate = metrics["data"]["default_rate"]
    mixed = int(((profiles.defaults > 0) & (profiles.defaults < profiles.records)).sum())
    mixed_records = int(profiles.loc[(profiles.defaults > 0) & (profiles.defaults < profiles.records), "records"].sum())
    keys = ["f1", "precision", "recall", "specificity", "balanced_accuracy", "roc_auc", "average_precision"]
    labels = ["F1", "Precision", "Recall", "Specificity", "Balanced accuracy", "ROC AUC", "Average precision"]
    panels = []
    for name, title, description in [
        ("row", "Familiar profile population", "Stratified row splits allow recurring profiles across folds."),
        ("group", "Unseen profile stress test", "Identical profiles stay together in outer and inner folds."),
    ]:
        section = metrics["validation"][name]
        m = section["pooled"]
        matrix = table(["Observed / predicted", "Non-default", "Default"],
                       [["Non-default", m["tn"], m["fp"]], ["Default", m["fn"], m["tp"]]])
        folds = table(["Fold", "Records", "Threshold", "F1", "ROC AUC"],
                      [[f["fold"], f["records"], f'{f["threshold"]:.3f}', f'{f["f1"]:.3f}', f'{f["roc_auc"]:.3f}']
                       for f in section["folds"]])
        panels.append(f"<section id='{name}'><h2>{title}</h2><p>{description}</p><div class='twocol'><div>{bars([(label,m[key]) for label,key in zip(labels,keys)])}</div>"
                      f"<div><h3>Confusion counts</h3>{matrix}<h3>Outer folds</h3>{folds}</div></div>{diagnostic_panels(name, section['curves'], m, rate)}</section>")
    profile_rows = [[i+1, int(p.records), int(p.defaults), pct(p.default_rate)] for i,p in enumerate(profiles.head(10).itertuples())]
    feature_rows = [[f.feature, f.distinct_values, f.missing, "Yes" if f.used_by_model else "No"] for f in features.itertuples()]
    coefficient_rows = [[f.encoded_feature.replace("features__", ""), f'{f.coefficient:+.3f}'] for f in effects.itertuples()]
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Credit risk | Analytical report</title><style>
*{{box-sizing:border-box}} body{{margin:0;background:#f3f1ec;color:#222b3a;font:15px/1.65 system-ui,sans-serif}}
main{{max-width:1120px;margin:auto;padding:36px 24px 60px}} header{{border-top:7px solid #243b55;padding:24px 0 18px}}
h1{{font-size:clamp(34px,6vw,58px);line-height:1.04;letter-spacing:-.04em;margin:8px 0 18px;font-family:Georgia,serif;font-weight:normal}}
h2{{font-size:23px;margin:0 0 12px;line-height:1.2}} h3{{font-size:15px;margin:18px 0 6px}}
.eyebrow{{font-size:12px;text-transform:uppercase;letter-spacing:.14em;font-weight:700;color:#576274}}
svg{{display:block;width:100%;height:auto;margin:16px 0}} section{{background:#fff;border:1px solid #d8d5ce;padding:24px;margin:18px 0}} p{{max-width:85ch}}
.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0}} .stat{{border-top:2px solid #b2763f;padding:12px;background:#fff}}
.stat b{{display:block;font-size:27px;font-variant-numeric:tabular-nums}} .stat span{{color:#536070}}
.twocol{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:28px}} .barrow{{display:grid;grid-template-columns:145px 1fr 60px;align-items:center;gap:10px;margin:12px 0}}
.track{{height:10px;background:#e7e9ed}} .track i{{display:block;height:100%;background:#466887}} .barrow b{{text-align:right;font-variant-numeric:tabular-nums}}
.diagnostic{{min-width:0;margin:12px 0;padding:14px;border-top:2px solid #d8d5ce}} .diagnostic svg{{font-size:11px;fill:#243b55}} .legend{{display:flex;flex-wrap:wrap;gap:8px 16px;font-size:12px}} .legend i{{display:inline-block;width:10px;height:10px;margin-right:6px}} .threshold-explorer{{margin-top:24px;padding:18px;background:#f3f1ec}} .threshold-explorer input{{display:block;width:100%;accent-color:#466887}} .threshold-stats{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}} .threshold-stats b{{display:block;font-size:20px}} details{{margin:14px 0}} summary{{cursor:pointer;font-weight:600}} .profile-chart svg{{min-width:700px}} .mobile-chart-note{{display:none;color:#536070;font-size:13px}} .profile-chart:focus-visible{{outline:2px solid #466887;outline-offset:3px}} .scroll{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}} th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #e1e2e5}} th{{background:#e9edf1}}
nav a{{color:#355e86;font-weight:600}} nav{{display:flex;flex-wrap:wrap;gap:8px}} small{{color:#4a5665}} footer{{border-top:1px solid #c9c6bf;padding-top:16px;color:#4a5665}}
@media(max-width:720px){{.mobile-chart-note{{display:block}} main{{padding:20px 12px}} section{{padding:16px}} .twocol{{grid-template-columns:minmax(0,1fr)}} .stats{{grid-template-columns:1fr 1fr}} .threshold-stats{{grid-template-columns:1fr 1fr}} .barrow{{grid-template-columns:110px 1fr 54px;font-size:13px}}}}
</style></head><body><main><header><div class="eyebrow">Applied credit risk research / {escape(metrics["model"])}</div>
<h1>Credit default prediction</h1><p>Discrimination and generalisation across aggregated borrower profiles. Validation metrics come from nested cross-validation on labelled records.</p><nav aria-label="Report sections"><a href="#data">Data</a> · <a href="#row">Row validation</a> · <a href="#group">Profile validation</a> · <a href="#effects">Feature effects</a></nav></header>
<div class="stats"><div class="stat"><b>{total:,}</b><span>Labelled records</span></div><div class="stat"><b>{pct(rate)}</b><span>Observed default rate</span></div><div class="stat"><b>{len(profiles)}</b><span>Distinct profiles</span></div><div class="stat"><b>{metrics["data"]["unlabelled"]:,}</b><span>Unlabelled records</span></div></div>
<section id="data"><h2>What the data can tell us</h2><p>{mixed} profiles contain both outcomes, accounting for {mixed_records:,} labelled records. Identical model inputs can have different outcomes. Grouped validation examines how the model behaves when these profile descriptions are unseen.</p>
<p class="mobile-chart-note">Scroll the chart horizontally to inspect individual profile rates.</p>
<div class="profile-chart scroll" tabindex="0" role="region" aria-label="Scrollable profile distribution chart">{profile_distribution_svg(profiles)}</div>
<div class="twocol"><div><h3>Class distribution</h3>{bars([("Non-default",1-rate),("Default",rate)])}</div><div><h3>Ten most frequent profiles</h3>{table(["Profile rank","Records","Defaults","Default rate"], profile_rows)}</div></div></section>
{''.join(panels)}
<section><h2>Feature inventory</h2>{table(["Characteristic","Distinct values","Missing","Used"], feature_rows)}</section>
<section id="effects"><h2>Fitted feature effects</h2><p>Coefficients reflect associations on the encoded scale. They are not causal estimates.</p>{table(["Encoded characteristic","Coefficient"], coefficient_rows)}</section>
<section><h2>Final scoring configuration</h2><p>Selected classification threshold: <strong>{metrics["final_threshold"]:.3f}</strong>. Scores on unlabelled records have no verified outcomes and cannot be used to estimate performance.</p><p>Weighted scores and separately calibrated estimates are both exported. Calibration was assessed only within this dataset and does not establish real-world probabilities of default. Profile construction used source covariates before splitting. The study does not establish external, temporal or fairness performance, and is not suitable for lending decisions.</p></section>
<footer>Research and education only. Generated from the local data and model run.</footer></main>{EXPLORER_SCRIPT}</body></html>"""
    path.write_text(page, encoding="utf-8")
