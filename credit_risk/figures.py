"""Draw the profile distribution from labelled data without external plotting dependencies."""
from pathlib import Path
from math import sqrt
from .data import load_data, profile_summary


def profile_distribution_svg(profiles):
    rows = sorted([(int(p.records), int(p.defaults)) for p in profiles.itertuples()],
                  key=lambda p: (p[1] / p[0], p[0], p[1]))
    total = sum(n for n, d in rows)
    overall = sum(d for n, d in rows) / total
    mixed = sum(0 < d < n for n, d in rows)
    upper = max(.65, max(d / n for n, d in rows))
    def y(rate):
        return 310 - 220 * rate / upper
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 390" role="img" aria-label="Observed default rates across {len(rows)} profiles, sorted from low to high. {mixed} have both outcomes.">']
    parts += ['<rect width="940" height="390" fill="#f7f5f0"/>',
              '<rect width="940" height="5" fill="#243b55"/>',
              '<g font-family="Arial, sans-serif" fill="#243b55">',
              '<text x="30" y="33" font-size="13" font-weight="bold" letter-spacing="2">CREDIT RISK / PROFILE ANALYSIS</text>',
              '<text x="30" y="64" font-size="25" font-weight="bold">Identical profiles, different outcomes</text>',
              '<text x="30" y="84" font-size="12" fill="#536070">Each point represents one recurring profile. Point size reflects the number of labelled records.</text>']
    for step in range(int(upper * 10) + 1):
        rate = step / 10
        parts.append(f'<line x1="72" y1="{y(rate):.2f}" x2="882" y2="{y(rate):.2f}" stroke="#d7dbe0"/>')
        parts.append(f'<text x="61" y="{y(rate)+4:.2f}" text-anchor="end" font-size="11">{rate:.0%}</text>')
    for i, (n, d) in enumerate(rows):
        x = 72 + 810 * i / max(1, len(rows) - 1)
        parts.append(f'<circle cx="{x:.2f}" cy="{y(d/n):.2f}" r="{2.7+sqrt(n)/7:.2f}" fill="#466887" fill-opacity=".75"><title>{d} defaults / {n} records ({d/n:.2%})</title></circle>')
    parts += [f'<line x1="72" y1="{y(overall):.2f}" x2="882" y2="{y(overall):.2f}" stroke="#a46b37" stroke-width="2" stroke-dasharray="5 4"/>',
              f'<rect x="701" y="{y(overall)-24:.2f}" width="181" height="19" fill="#f7f5f0"/>',
              f'<text x="880" y="{y(overall)-10:.2f}" text-anchor="end" font-size="12" font-weight="bold" fill="#8c5426">Overall rate {overall:.2%}</text>',
              '<text x="72" y="330" font-size="11">Lowest rate</text><text x="882" y="330" font-size="11" text-anchor="end">Highest rate</text>',
              f'<text x="30" y="364" font-size="13" font-weight="bold">{mixed} of {len(rows)} profiles contain both outcomes.</text>',
              f'<text x="910" y="364" font-size="12" text-anchor="end" fill="#536070">{total:,} labelled records · observed rates, not predictions</text>',
              '</g></svg>']
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    train, _ = load_data(root / "data")
    destination = root / "docs" / "assets" / "profile-distribution.svg"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(profile_distribution_svg(profile_summary(train)), encoding="utf-8")
