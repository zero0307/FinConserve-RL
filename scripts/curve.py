import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

root = Path(__file__).resolve().parents[1] / "results"
with (root / "ipac_vs_vote.csv").open(encoding="utf-8-sig") as file:
    data = {
        (r["arm"], r["method"], int(r["N"])): r for r in csv.DictReader(file) if r["scope"] == "overall"
    }
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
ink = "#152E44"
muted = "#455D70"
blue = "#116999"
orange = "#BB541B"
fig = plt.figure(figsize=(11.4, 8.8), facecolor="white")
fig.text(0.043, 0.949, "Top-2 exact match across sampling budgets", size=20, weight="bold", color=ink)
fig.text(
    0.043,
    0.91,
    "Wharton held-out set    /    5,492 fiscal-year pairs    /    662 companies    /    32 shared draws per pair",
    fontsize=10,
    color=muted,
)
fig.legend(
    handles=[
        Line2D([0], [0], color=blue, marker="o", markersize=4, lw=1.6, label="IPAC"),
        Line2D([0], [0], color=orange, ls="--", lw=1.6, label="Majority vote"),
    ],
    loc="upper left",
    bbox_to_anchor=(0.033, 0.896),
    frameon=False,
    ncol=2,
    fontsize=10,
    labelcolor=ink,
)
fig.text(0.574, 0.864, "DECODING", size=9, weight="bold", color=muted)
fig.text(0.957, 0.864, "TOP-2 EM, %  [95% CI]", ha="right", weight="bold", size=9, color=muted)
groups = [
    ("A2-7B", 77.86, 78.26),
    ("M2-3B", 76.37, 76.77),
    ("M2-7B", 77.4, 77.8),
    ("M2-14B", 77.63, 78.03),
    ("B3-7B", 72.95, 73.95),
]
for i, (name, lo, hi) in enumerate(groups):
    y = 0.843 - i * 0.143
    fig.add_artist(Line2D([0.043, 0.957], [y, y], color="#CCD9E0", lw=0.7, transform=fig.transFigure))
    fig.text(0.043, y - 0.066, name, fontsize=10, weight="bold", color=ink, va="center")
    axis = fig.add_axes([0.184, y - 0.116, 0.349, 0.094])
    ns = np.arange(1, 33)
    for method, color, style in [("ipac", blue, "-"), ("majority", orange, "--")]:
        v = [float(data[name.lower(), method, n]["top2_em_pct"]) for n in ns]
        assert min(v) > lo and max(v) < hi
        axis.plot(
            ns, v, color=color, ls=style, lw=1.65, marker="o" if method == "ipac" else None, ms=2.8
        )
    axis.set_ylim(lo, hi)
    axis.set_xlim(0.5, 32.5)
    axis.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    axis.set_yticks(np.linspace(lo, hi, 3))
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.tick_params(labelsize=8.5, colors=muted, labelbottom=i == 4)
    axis.grid(axis="y", color="#E0E7EB", lw=0.6)
    if i == 4:
        axis.set_xlabel("Sample count N", fontsize=10, labelpad=6, color=ink)
    for j, (title, m, n) in enumerate(
        [("IPAC   N = 1", "ipac", 1), ("IPAC   N = 32", "ipac", 32), ("Vote   N = 32", "majority", 32)]
    ):
        r = data[name.lower(), m, n]
        v, l, h = [float(r["top2_em_pct" + s]) for s in ("", "_lo95", "_hi95")]
        fig.text(
            0.574,
            y - 0.036 - j * 0.035,
            title,
            fontsize=10,
            color=blue if m == "ipac" else orange,
            va="center",
        )
        fig.text(
            0.957,
            y - 0.036 - j * 0.035,
            f"{v:.2f}  [{l:.2f}, {h:.2f}]",
            ha="right",
            va="center",
            color=ink,
            fontsize=10,
            family="DejaVu Sans Mono",
        )
fig.text(
    0.043,
    0.046,
    "Each budget uses the first N draws. N = 1 is sampled. Vertical scales vary by panel. Intervals are pointwise,",
    fontsize=9,
    color=muted,
)
fig.text(
    0.043,
    0.025,
    "based on 1,000 company-cluster bootstrap resamples. The CSV contains all 32 estimates and intervals for each method.",
    fontsize=9,
    color=muted,
)
output = root.parent / "artifacts/replayed"
output.mkdir(exist_ok=True, parents=True)
fig.savefig(output / "IPAC_Top2_EM.pdf")
fig.savefig(output / "preview.png", dpi=102)
