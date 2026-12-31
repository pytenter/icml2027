"""Rebuild the two single-output diagnostics with `python plot_ef.py`.

Inputs are the released single104 cf_oof.csv and cost.csv. The companion
legend.pdf uses color for model, fill and line style for context length.
"""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parent
INK = "#222b32"
SERIES = [
    ("9B", "8K",  "#4e79a7", "o"),
    ("9B", "32K", "#4e79a7", "o"),
    ("4B", "8K",  "#499c89", "s"),
    ("4B", "32K", "#499c89", "s"),
]
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42,
    "axes.linewidth": .62, "axes.edgecolor": "#3c4851",
    "axes.labelcolor": INK, "text.color": INK, "axes.axisbelow": True,
    "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def panel(left, title):
    # Exact size and baselines of the three lower panels in the two-column float.
    fig = plt.figure(figsize=(162/72, 156/72))
    ax = fig.add_axes([left/162, 43/156, 122.6/162, 108.4/156])
    ax.tick_params(labelsize=7.1, length=2.65, width=.60, pad=2)
    ax.grid(axis="y", color="#e3e8ec", linewidth=.41)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.text(.5, 7.8/156, title, ha="center", va="center", size=7.7, weight="bold")
    return fig, ax


def save(fig, name):
    fig.savefig(ROOT / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def prediction():
    rows = [r for r in read("cf_oof.csv") if r["arm"] == "history_cf"]
    assert len(rows) == 52
    fig, ax = panel(33.55, "(e) Future prefix prediction")
    ax.set(xlim=(.7, 13.3), xticks=range(1, 14, 2),
           ylim=(.795, 1.005), yticks=[.80, .85, .90, .95, 1.00])
    ax.grid(axis="x", color="#e3e8ec", linewidth=.41)
    ax.set_xlabel(r"Observed draft length $m$", labelpad=1.4)
    ax.set_ylabel(r"AUROC for $L_{15}\geq m+2$", labelpad=1.7)
    ax.axvline(2, color="#8593a0", lw=.64, ls=(0, (2.3, 1.9)), zorder=1)
    values = []
    for model, context, color, marker in SERIES:
        group = sorted((r for r in rows if (r["model"], r["dataset"]) == (model, context)),
                       key=lambda r: int(r["m"]))
        depths = [int(r["m"]) for r in group]
        assert depths == list(range(1, 14))
        assert all(int(r["target"]) == m + 2 for r, m in zip(group, depths))
        auc = [float(r["auroc"]) for r in group]
        values.append(auc[1])
        solid = context == "8K"
        ax.plot(depths, auc, color=color, lw=1.1, ls="-" if solid else (0, (3, 1.8)),
                marker=marker, ms=2.64, mew=.68, mfc=color if solid else "white")
    ax.text(2.6, .869, "2 observed → 4 total", fontsize=7.15, weight="bold", color="#3c4851")
    ax.text(2.6, .851, f"AUROC {min(values):.3f}–{max(values):.3f}",
            fontsize=6.96, color="#3c4851", bbox=dict(facecolor="white", edgecolor="none", pad=.5))
    save(fig, "Fig2e.pdf")


def cost():
    rows = read("cost.csv")
    assert len(rows) == 16 and sum(int(r["pairs"]) for r in rows) == 256
    fig, ax = panel(34.2, "(f) Cost of final reassessment")
    ax.set(xlim=(-.5, 3.5), xticks=range(4), xticklabels=["3", "5", "8", "12"],
           ylim=(.646, .708), yticks=[.65, .66, .67, .68, .69, .70])
    ax.set_xlabel(r"Fixed draft depth $k$", labelpad=1.4)
    ax.set_ylabel("Extra time per verification (ms)", labelpad=1.7)
    for i, (model, context, color, marker) in enumerate(SERIES):
        group = sorted((r for r in rows if (r["model"], r["dataset"]) == (model, context)),
                       key=lambda r: int(r["k"]))
        assert [int(r["k"]) for r in group] == [3, 5, 8, 12]
        # Preserve asymmetric paired bootstrap limits when converting µs to ms.
        ys = [float(r["microsec"]) / 1000 for r in group]
        lo = [y - float(r["lo95"]) / 1000 for y, r in zip(ys, group)]
        hi = [float(r["hi95"]) / 1000 - y for y, r in zip(ys, group)]
        assert all(v >= 0 for v in lo + hi)
        xs = [k + (i - 1.5) * .18 for k in range(4)]
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=marker, color=color, ms=3.15, mew=.85,
                    mfc=color if context == "8K" else "white", capsize=1.5, elinewidth=.82)
    save(fig, "Fig2f.pdf")


if __name__ == "__main__":
    prediction()
    cost()
