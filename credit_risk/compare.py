"""Generate a single cross-model research summary from the completed runs."""
import argparse
import json
from html import escape
from pathlib import Path


def compare(root):
    entries = [("ordinal", root), ("categorical", root / "categorical"), ("topology", root / "topology")]
    runs = []
    for name, path in entries:
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        if metrics["model"] != name:
            raise ValueError(f"Expected {name} model in {path}")
        runs.append((name, path, metrics))
    signature = lambda m: (m["data"], m["seed"], m["outer_folds"], m["inner_folds"])
    if any(signature(m) != signature(runs[0][2]) for _, _, m in runs):
        raise ValueError("The run configurations do not agree.")
    rows = []
    for name, path, metrics in runs:
        link = "report.html" if name == "ordinal" else f"{name}/report.html"
        for scheme in ("row", "group"):
            m = metrics["validation"][scheme]["pooled"]
            rows.append(f'<tr><td><a href="{link}">{escape(name.title())}</a></td><td>{scheme.title()}</td>'
                        + "".join(f'<td>{m[k]:.4f}</td>' for k in ("f1","roc_auc","average_precision","brier_calibrated","brier_reference"))
                        + "</tr>")
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Credit risk research | Model comparison</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;color:#243b55;background:#f3f1ec;margin:0}}main{{max-width:1100px;margin:auto;padding:32px 20px}}h1{{font:normal clamp(32px,6vw,56px) Georgia,serif;border-top:7px solid #243b55;padding-top:24px}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}th,td{{padding:12px;text-align:left;border-bottom:1px solid #d8d5ce}}th{{background:#e9edf1}}a{{color:#355e86}}p{{max-width:80ch}}</style>
<main><h1>Credit risk model comparison</h1><p>All three models use the same two nested validation schemes. Follow the model links for the full analytical reports. Run the optional ordinal feature sensitivity analysis as described in the README.</p><div class="scroll"><table><thead><tr><th>Model</th><th>Validation</th><th>F1</th><th>ROC AUC</th><th>Average precision</th><th>Calibrated Brier</th><th>Reference Brier</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div><p>Results describe internal validation only. Small differences do not establish statistical superiority. Lower Brier scores are better; the reference is the corresponding outer training prevalence.</p><p>Research and education only. Not suitable for lending decisions.</p></main></html>"""
    (root / "comparison.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compare(parser.parse_args().root)
