"""Rebuild Figure 4 from the nine-point single-output sweep on RTX 4090 D.

The CSV gives percentage changes from tau=0.40 and paired percentile
intervals. The figure uses the four-benchmark decoding aggregates.
"""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
with (ROOT / "aggregate.csv").open(encoding="utf-8", newline="") as f:
    rows = [r for r in csv.DictReader(f)
            if r["scope"] == "four" and r["metric"] == "decode"]

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "text.color": "#202c39", "axes.labelcolor": "#202c39",
    "xtick.color": "#293542", "ytick.color": "#293542", "axes.axisbelow": True,
})
fig, ax = plt.subplots(figsize=(6.25, 3.05), dpi=325)
fig.subplots_adjust(left=.121, right=.986, bottom=.197, top=.954)
ticks = np.arange(20, 61, 5) / 100
for model, color, marker, style in [
    ("9B", "#1765A3", "o", "-"), ("4B", "#BC501E", "s", (0, (4, 2))),
]:
    data = sorted((r for r in rows if r["model"] == model), key=lambda r: float(r["tau"]))
    x, y, lo, hi = (np.array([float(r[col]) for r in data])
                    for col in ("tau", "gain_vs_040_pct", "lo95", "hi95"))
    assert np.array_equal(x, ticks) and y[4] == 0
    assert (lo <= y).all() and (y <= hi).all()
    ax.fill_between(x, lo, hi, color=color, alpha=.13, linewidth=0)
    ax.plot(x, y, marker=marker, linestyle=style, color=color, label="Qwen3.5-" + model,
            lw=1.8, ms=5, markeredgewidth=.8, markeredgecolor="white", zorder=5)

ax.axvline(.4, color="#566475", linewidth=1.05, ls=(0, (3, 2)), zorder=1)
ax.axhline(0, color="#738193", linewidth=.86, zorder=1)
ax.set_xticks(ticks)
ax.set_xlim(.186, .614)
ax.set_ylim(-7.05, 2.05)
ax.set_yticks(np.arange(-6, 3, 2))
ax.yaxis.grid(True, color="#dae0e6", lw=.65)
ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
ax.tick_params(axis="both", length=3, width=.75, labelsize=9.2, pad=4)
ax.spines[["top", "right"]].set_visible(False)
for side in ["bottom", "left"]:
    ax.spines[side].set_color("#758193")
    ax.spines[side].set_linewidth(.75)
ax.set_xlabel(r"Drafting penalty $\tau$", labelpad=5, fontsize=10.5)
ax.set_ylabel("Decode throughput change (%)", labelpad=5, fontsize=10.3)
ax.legend(loc="lower right", frameon=False, handlelength=2.1, fontsize=9.6,
          borderaxespad=.45, handletextpad=.65)
ax.text(.391, -5.83, "Default", ha="right", va="center", fontsize=9.35, color="#415263")
ax.get_xticklabels()[4].set_fontweight("bold")
options = dict(facecolor="white", bbox_inches="tight", pad_inches=.055)
fig.savefig(ROOT / "DraftLatch_Tau.pdf", **options,
            metadata={"Title": "Sensitivity of decoding throughput to the drafting penalty",
                      "CreationDate": None})
fig.savefig(ROOT / "DraftLatch_Tau.png", **options)
plt.close(fig)
