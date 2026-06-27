"""Draw the operations readout from aggregate evidence only."""

import csv
from html import escape
from pathlib import Path

folder = Path(__file__).resolve().parent / "artifacts"
with (folder / "holdout.csv").open() as stream:
    records = {
        r["model"]: r for r in csv.DictReader(stream) if float(r["budget"]) == 0.02
    }
a = records["logistic"]
b = records["lightgbm"]
c = records["fixed_cut"]
assert a["reviewed"] == b["reviewed"]
extra = int(b["found"]) - int(a["found"])
over = int(c["reviewed"]) - int(b["reviewed"])
xs = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="455" viewBox="0 0 1040 455" role="img" aria-labelledby="title desc">',
    '<title id="title">Monthly fraud screening at two percent review capacity</title>',
    '<desc id="desc">Out-of-time evaluation of synthetic account applications. Same review volume for both rankers.</desc>',
]
ink = "#132d42"
muted = "#40576a"
teal = "#006a62"


def rect(x, y, w, h, color):
    xs.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')


def label(x, y, t, size=19, col=ink, bold=400, align="start"):
    xs.append(
        f'<text x="{x}" y="{y}" font-family="Segoe UI,Arial,sans-serif" font-size="{size}" font-weight="{bold}" fill="{col}" text-anchor="{align}">{escape(t)}</text>'
    )


rect(0, 0, 1040, 455, "#f7fafc")
rect(0, 0, 1040, 6, teal)
label(36, 46, "ACCOUNT REVIEW    /    BAF BASE    /    MONTHS 6–7", 16, teal, 700)
label(
    36,
    94,
    f"{extra:,} more fraud cases in the same {int(b['reviewed']):,} reviews",
    35,
    ink,
    700,
)
label(
    36,
    131,
    f"{int(b['n']):,} synthetic applications   ·   {int(b['fraud']):,} fraud labels   ·   2% monthly review capacity",
    20,
    muted,
)
label(36, 183, "Ranking method", 17, muted, 600)
label(270, 183, "Fraud cases sent to review", 17, muted, 600)
label(839, 183, "Recall", 17, muted, 600, "end")
label(1000, 183, "False referrals", 17, muted, 600, "end")
for idx, (name, key) in enumerate(
    [
        ("Depth-3 tree", "shallow_tree"),
        ("Logistic regression", "logistic"),
        ("Without activity¹", "gbm_without_activity"),
        ("LightGBM", "lightgbm"),
    ]
):
    r = records[key]
    color = teal if idx == 3 else "#4e6e89"
    y = 220 + idx * 42
    label(36, y, name, 20, teal if idx == 3 else ink, 700 if idx == 3 else 400)
    width = 350 * int(r["found"]) / max(int(rec["found"]) for rec in records.values())
    rect(270, y - 17, round(width, 2), 19, color)
    label(283 + int(width), y, r["found"], 20, color, 700)
    label(839, y, f"{float(r['recall']):.2%}", 20, ink, 600, "end")
    label(1000, y, f"{int(r['false_referrals']):,}", 20, ink, 600, "end")
rect(36, 368, 964, 1, "#c7d5de")
label(
    36,
    399,
    f"A fixed score cut-off added {over:,} reviews for {int(c['found']) - int(b['found']):,} additional fraud cases.",
    21,
    ink,
    600,
)
label(
    36,
    430,
    "¹ LightGBM excluding nine activity, reuse and session features. Counts combine two monthly queues.",
    16,
    muted,
)
xs.append("</svg>")
(folder / "review.svg").write_text("\n".join(xs), encoding="utf8")
