"""Rebuild the single-column Figure 4 from the RTX 4090 D penalty sweep.

The bracket refers to four-benchmark point estimates. The shading shows
paired percentile intervals for each comparison to the default.
"""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
INK, SLATE, GREEN = "#203448", "#506479", "#00695B"
WIDTH, HEIGHT = 234, 113  # PDF points at the paper's 3.25-inch column width
TICKS = np.arange(20, 61, 5) / 100
DEFAULT = 0.40
LEFT, RIGHT = 0.35, 0.55

mpl.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7.15,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    "mathtext.cal": "Liberation Sans:italic", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 9,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.axisbelow": True, "axes.linewidth": .48,
})


def plot_model(ax, rows, model, color, style, marker, size):
    data = sorted((r for r in rows if r["model"] == model), key=lambda r: float(r["tau"]))
    x, y, lo, hi = (np.array([float(r[col]) for r in data])
                    for col in ("tau", "gain_vs_040_pct", "lo95", "hi95"))
    assert np.array_equal(x, TICKS) and y[x == DEFAULT].item() == 0
    assert (lo <= y).all() and (y <= hi).all()
    selected = (LEFT <= x) & (x <= RIGHT)
    assert selected.sum() == 5 and np.all(np.abs(y[selected]) < 1)

    ax.fill_between(x, lo, hi, color=color, alpha=.135, linewidth=0, zorder=1.6)
    ax.plot(x, y, lw=1.12, linestyle=style, color=color, zorder=2.5)
    peak = np.argmax(y)
    other = np.arange(len(x)) != peak
    ax.plot(x[other], y[other], color=color, lw=0, marker=marker, ms=size,
            mew=.46, mec="white", zorder=3.4)
    ax.plot(x[peak], y[peak], color=color, marker="*", ms=7.2,
            mew=.43, mec="white", zorder=3.6)
    return Line2D([], [], marker=marker, ms=size, linestyle=style, color=color, lw=1.12,
                  mew=.41, mec="white", label="Qwen3.5-" + model)


def main():
    with (ROOT / "aggregate.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["scope"] == "four" and r["metric"] == "decode"]

    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=210, facecolor="white")
    ax = fig.add_axes([24 / WIDTH, 23 / HEIGHT, 201.7 / WIDTH, (HEIGHT - 39) / HEIGHT])
    ax.set_xlim(.186, .614)
    ax.set_ylim(-6.45, 1.93)
    ax.set_yticks([-6, -4, -2, 0, 2])
    ax.set_yticklabels(["−6", "−4", "−2", "0", "+2"])
    ax.set_xticks(TICKS)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="both", labelsize=7.15, pad=2, length=2, width=.46, color=SLATE)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.yaxis.grid(color="#D7E0E6", lw=.42)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#6D7D88")
    ax.get_xticklabels()[list(TICKS).index(DEFAULT)].set_fontweight("bold")
    ax.get_yticklabels()[3].set_fontweight("bold")
    ax.set_xlabel(r"Drafting penalty $\tau$", fontsize=8.15, labelpad=2)
    ax.set_ylabel("Throughput change (%)", fontsize=8, labelpad=2.4)
    ax.axhline(0, color="#7D909F", lw=.60, zorder=1)
    ax.axvline(DEFAULT, color=SLATE, ls=(0, (2, 2)), lw=.68, zorder=1)
    ax.text(DEFAULT - .009, -5.30, "Default", fontsize=7.05, color=SLATE, va="center",
            ha="right", fontweight="bold")

    handles = [
        plot_model(ax, rows, "9B", "#0A589A", "-", "o", 4.7),
        plot_model(ax, rows, "4B", "#C45112", (0, (3.2, 1.6)), "s", 3.2),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(.996, .058),
              fontsize=7.05, frameon=True, edgecolor="none", facecolor="white",
              framealpha=1, fancybox=False, handlelength=2, borderaxespad=0,
              handletextpad=.58, borderpad=.2, labelspacing=.46)
    ax.plot([LEFT, LEFT, RIGHT, RIGHT], [1.93, 2.26, 2.26, 1.93],
            color=GREEN, lw=.8, clip_on=False, zorder=4, solid_capstyle="butt")
    ax.annotate("Within 1% of default", ((LEFT + RIGHT) / 2, 2.26), xytext=(0, 2),
                textcoords="offset points", ha="center", va="bottom", annotation_clip=False,
                color=GREEN, fontsize=7.35, fontweight="bold")

    fig.savefig(ROOT / "DraftLatch_Tau.pdf",
                metadata={"Title": "DraftLatch | Sensitivity to the drafting penalty",
                          "CreationDate": None, "ModDate": None})
    fig.savefig(ROOT / "DraftLatch_Tau.png", dpi=480)
    plt.close(fig)


if __name__ == "__main__":
    main()
