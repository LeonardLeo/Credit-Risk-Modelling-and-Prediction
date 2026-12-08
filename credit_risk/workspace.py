"""Assemble the completed research reports into one offline entry point."""
import argparse
import json
from html import escape
from pathlib import Path
import pandas as pd


def render(root):
    m = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    if m["model"] != "ordinal":
        raise ValueError("The main report must be ordinal.")
    data, row, group = m["data"], m["validation"]["row"]["pooled"], m["validation"]["group"]["pooled"]
    effects = pd.read_csv(root / "feature_ablation_summary.csv")
    sensitivity = pd.read_csv(root / "reporting_sensitivity.csv")
    links = [
        ("01", "report.html", "Data and ordinal model", "Profile structure, validation, probability reliability and threshold exploration."),
        ("02", "comparison.html", "Model comparison", "Three modelling approaches evaluated on matched row and profile splits."),
        ("03", "interpretation.html", "Feature sensitivity", "Individual characteristic removal and held-out category diagnostics."),
        ("04", "robustness.html", "Reporting sensitivity", "Separate financial and reporting variables, with paired profile resampling."),
        ("05", "categorical/report.html", "Categorical model", "One-hot representation without explicit category order."),
        ("06", "topology/report.html", "Topological investigation", "Persistent homology in local profile neighbourhoods."),
    ]
    if any(not (root / url).is_file() for _,url,_,_ in links):
        raise ValueError("Generate all six reports before building the workspace.")
    cards = "".join(f'<a class="report-link" href="{url}"><span class="number">{n}</span><div><h3>{escape(title)}</h3><p>{escape(description)}</p></div><span aria-hidden="true" class="arrow">→</span></a>' for n,url,title,description in links)
    top = effects.loc[effects.scheme == "row"].sort_values("mean_auc_change", ascending=False).iloc[0]
    financial = sensitivity.loc[(sensitivity.scheme == "group") & (sensitivity.variant == "financial")].iloc[0]
    report_only = sensitivity.loc[(sensitivity.scheme == "group") & (sensitivity.variant == "reporting")].iloc[0]
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Credit risk research workspace</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f5f2ec;color:#233044;font:15px/1.6 system-ui,sans-serif}}main{{max-width:1160px;margin:auto;padding:30px 24px 56px}}header{{background:#243b55;color:#fff;padding:36px 36px 30px;border-top:6px solid #c18a54}}.eyebrow{{font-weight:700;letter-spacing:.15em;text-transform:uppercase;font-size:11px;color:#e2c29f}}h1{{font:normal clamp(36px,5.8vw,66px)/1.05 Georgia,serif;letter-spacing:-.035em;margin:16px 0}}header p{{max-width:80ch;color:#e0e7ec}}.intro{{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin:24px 0}}.statline{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:18px 0 28px}}.stat{{padding:12px 14px;background:white;border-top:3px solid #a46b37}}.stat b{{display:block;font-size:28px;font-variant-numeric:tabular-nums}}.stat span{{font-size:13px;color:#536070}}.panel{{background:#fff;border:1px solid #d8d5ce;padding:22px;min-width:0}}h2{{font:normal 27px/1.2 Georgia,serif;margin:0 0 14px}}h3{{margin:0;font-size:16px}}.metric{{display:grid;grid-template-columns:1fr auto;gap:8px;border-bottom:1px solid #e1e2e5;padding:10px 0}}.metric b{{font-variant-numeric:tabular-nums}}.finding{{background:#e9edf1;border-left:3px solid #466887;padding:14px;margin:14px 0}}.reports{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:16px 0 26px}}.report-link{{display:grid;grid-template-columns:38px minmax(0,1fr) 18px;gap:12px;align-items:start;text-decoration:none;color:#233044;padding:20px;background:#fff;border:1px solid #d8d5ce}}.report-link:hover,.report-link:focus-visible{{outline:2px solid #466887;outline-offset:2px}}.number{{font-weight:bold;color:#89582f;font-size:13px}}.report-link p{{margin:6px 0 0;color:#536070;font-size:14px}}.arrow{{font-weight:bold;color:#355e86}}footer{{border-top:1px solid #d8d5ce;padding-top:18px;color:#536070}}@media(max-width:700px){{main{{padding:12px}}header{{padding:24px 18px}}.statline{{grid-template-columns:1fr 1fr}}.intro,.reports{{grid-template-columns:minmax(0,1fr)}}.panel{{padding:16px}}}}
</style></head><body><main><header><div class="eyebrow">Applied credit risk research / analytical workspace</div><h1>Credit risk modelling<br>and prediction</h1><p>How much predictive information survives aggregation of financial records? Explore the data, the three models and the limits of their performance from one place.</p></header>
<div class="statline"><div class="stat"><b>{data["labelled"]:,}</b><span>Labelled records</span></div><div class="stat"><b>{data["default_rate"]:.1%}</b><span>Observed default rate</span></div><div class="stat"><b>{data["distinct_profiles"]}</b><span>Distinct profiles</span></div><div class="stat"><b>{data["unlabelled"]:,}</b><span>Unlabelled records</span></div></div>
<div class="intro"><section class="panel"><h2>Model at a glance</h2><div class="metric"><span>Recurring-profile ROC AUC</span><b>{row["roc_auc"]:.3f}</b></div><div class="metric"><span>Unseen-profile ROC AUC</span><b>{group["roc_auc"]:.3f}</b></div><div class="metric"><span>Calibrated row Brier score</span><b>{row["brier_calibrated"]:.4f}</b></div><div class="metric"><span>Training-prevalence Brier reference</span><b>{row["brier_reference"]:.4f}</b></div><p>Ordinal logistic is the primary model. Its discrimination and probability improvements are modest.</p></section><section class="panel"><h2>Research findings</h2><div class="finding"><strong>{escape(top.feature)}</strong> had the largest mean row-fold AUC contribution ({top.mean_auc_change:+.4f}) when removed and refitted.</div><p>On unseen profiles, the financial-only model achieved AUC {financial.roc_auc:.3f}; reporting-only achieved {report_only.roc_auc:.3f}. Inspect the matched comparisons before interpreting these differences.</p><p>These are internal research results, not a basis for lending decisions.</p></section></div>
<h2>Explore the research</h2><div class="reports">{cards}</div><footer>Generated locally from completed research outputs. No external scripts or network access required. Data provenance, methodology and restrictions are documented in the repository.</footer></main></body></html>"""
    (root / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
