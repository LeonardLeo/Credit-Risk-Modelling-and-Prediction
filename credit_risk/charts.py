"""Accessible, dependency-free diagnostic charts and threshold exploration."""
from html import escape
import json


def chart(title, xlabel, ylabel, series, ymax=1.0, markers=False):
    """Draw a common [0, 1] horizontal domain and a configurable vertical domain."""
    x = lambda v: 56 + 350 * v
    y = lambda v: 228 - 190 * v / ymax
    parts = [f'<svg role="img" aria-label="{escape(title, quote=True)}" viewBox="0 0 440 278">',
             '<rect x="56" y="38" width="350" height="190" fill="#f7f5f0"/>']
    for i in range(5):
        f = i / 4
        parts += [f'<line x1="56" x2="406" y1="{y(f*ymax):.2f}" y2="{y(f*ymax):.2f}" stroke="#d4dae1"/>',
                  f'<text x="49" y="{y(f*ymax)+4:.2f}" text-anchor="end">{f*ymax:.0%}</text>',
                  f'<text x="{x(f):.2f}" y="245" text-anchor="middle">{f:.0%}</text>']
    parts += [f'<text x="231" y="267" text-anchor="middle">{escape(xlabel)}</text>',
              f'<text transform="translate(14 133) rotate(-90)" text-anchor="middle">{escape(ylabel)}</text>']
    for label, points, color, dashed in series:
        if not points:
            continue
        coords = " ".join(f"{x(a):.2f},{y(b):.2f}" for a,b in points)
        dash = ' stroke-dasharray="5 4"' if dashed else ''
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.4"{dash}/>')
        if markers and not dashed:
            for a,b in points:
                parts.append(f'<circle cx="{x(a):.2f}" cy="{y(b):.2f}" r="3" fill="{color}"><title>{escape(label)}: {a:.1%}, {b:.1%}</title></circle>')
    parts.append("</svg>")
    legend = "".join(f'<span><i style="background:{color}"></i>{escape(label)}</span>' for label, _, color, _ in series)
    return f'<figure class="diagnostic"><h3>{escape(title)}</h3>{"".join(parts)}<figcaption class="legend">{legend}</figcaption></figure>'


def diagnostic_panels(name, curves, metrics, observed_rate):
    blue, amber, muted = "#466887", "#a46b37", "#86919d"
    roc = curves["roc"]
    pr = curves["precision_recall"]
    def reliability_points(rows):
        return [(r["mean_probability"], r["observed_rate"]) for r in rows if r["records"]]
    hist = curves["score_histogram"]
    centres = [(a+b)/2 for a,b in zip(hist["edges"],hist["edges"][1:])]
    peak = max(hist["default"] + hist["non_default"])
    figures = [
        chart("Receiver operating characteristic", "False positive rate", "True positive rate",
              [("Model",list(zip(roc["x"],roc["y"])),blue,False),("No discrimination",[(0,0),(1,1)],muted,True)]),
        chart("Precision and recall", "Recall", "Precision",
              [("Model",list(zip(pr["x"],pr["y"])),blue,False),("Observed prevalence",[(0,observed_rate),(1,observed_rate)],muted,True)]),
        chart("Score distribution by observed outcome", "Weighted model score", "Share within outcome",
              [("Non-default",list(zip(centres,hist["non_default"])),blue,False),("Default",list(zip(centres,hist["default"])),amber,False)],
              ymax=max(.1, min(1.0, peak*1.1))),
        chart("Probability reliability", "Mean estimated probability", "Observed default rate",
              [("Unadjusted score",reliability_points(curves["raw_reliability"]),amber,False),
               ("Calibrated estimate",reliability_points(curves["calibrated_reliability"]),blue,False),
               ("Perfect agreement",[(0,0),(1,1)],muted,True)],markers=True),
    ]
    rows = "".join(f'<tr><td>{r["lower"]:.0%}–{r["upper"]:.0%}</td><td>{r["records"]:,}</td><td>{r["mean_probability"]:.1%}</td><td>{r["observed_rate"]:.1%}</td></tr>'
                   for r in curves["calibrated_reliability"] if r["records"])
    if not rows:
        raise ValueError("Reliability table is empty.")
    data = json.dumps(curves["thresholds"], allow_nan=False, separators=(",",":"))
    return f"""<div class="twocol">{"".join(figures)}</div>
<h3>Probability estimation</h3><p>Lower Brier scores and log loss indicate better probability estimates. The reference uses the default rate of each outer training fold.</p>
<div class="scroll"><table><thead><tr><th>Measure</th><th>Unadjusted</th><th>Calibrated</th><th>Reference</th></tr></thead><tbody>
<tr><td>Brier score</td><td>{metrics["brier_raw"]:.4f}</td><td>{metrics["brier_calibrated"]:.4f}</td><td>{metrics["brier_reference"]:.4f}</td></tr>
<tr><td>Log loss</td><td>{metrics["log_loss_raw"]:.4f}</td><td>{metrics["log_loss_calibrated"]:.4f}</td><td>{metrics["log_loss_reference"]:.4f}</td></tr>
</tbody></table></div><details><summary>Inspect probability bins and sample sizes</summary><div class="scroll"><table><thead><tr><th>Probability interval</th><th>Records</th><th>Mean estimate</th><th>Observed rate</th></tr></thead><tbody>{rows}</tbody></table></div></details>
<div class="threshold-explorer" data-explorer><h3>Explore classification thresholds</h3>
<p>Descriptive sensitivity on pooled held-out scores only. This does not change the model or its independently selected fold thresholds.</p>
<label for="threshold-{name}">Weighted score threshold <output data-value>0.50</output></label>
<input id="threshold-{name}" type="range" min="0" max="100" step="1" value="50">
<div class="threshold-stats" aria-live="polite"><span>Flagged <b data-key="flagged">—</b></span><span>Precision <b data-key="precision">—</b></span><span>Recall <b data-key="recall">—</b></span><span>F1 <b data-key="f1">—</b></span></div>
<script type="application/json">{data}</script></div>"""


EXPLORER_SCRIPT = """<script>
document.querySelectorAll('[data-explorer]').forEach(panel => {
  const values = JSON.parse(panel.querySelector('script').textContent);
  const input = panel.querySelector('input');
  const update = () => {
    const record = values[Number(input.value)];
    panel.querySelector('[data-value]').textContent = record.threshold.toFixed(2);
    panel.querySelectorAll('[data-key]').forEach(node => {
      node.textContent = (100 * record[node.dataset.key]).toFixed(1) + '%';
    });
  };
  input.addEventListener('input', update);
  update();
});
</script>"""
