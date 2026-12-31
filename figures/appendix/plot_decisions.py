"""Rebuild Figure 5 from the single-output replay counts at tau = 0.40."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "axes.linewidth": .6, "axes.edgecolor": "#415264",
    "axes.labelcolor": "#212d38", "text.color": "#212d38",
    "xtick.color": "#212d38", "ytick.color": "#212d38",
    "axes.spines.top": False, "axes.spines.right": False,
})
with (ROOT / "p1_actions.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 104
fig, axes = plt.subplots(1, 4, sharey=True, figsize=(486/72, 157/72))
fig.subplots_adjust(left=.063, right=.989, bottom=.17, top=.76, wspace=.097)
cells = ["9B_8K", "9B_32K", "4B_8K", "4B_32K"]
for ax, cell in zip(axes, cells):
    ax.set_title(cell.replace("_", "  ·  "), fontsize=8.3, weight="bold", pad=3)
    ax.set(xlim=(.6, 13.5), ylim=(0, 100), xticks=range(1, 14, 2),
           yticks=range(0, 101, 25))
    ax.tick_params(length=2, width=.6, labelsize=7.6, pad=2.4)
    ax.grid(axis="y", lw=.45, color="#dce5eb")
    # The archived flag records the Continue branch. At m=13 it reaches
    # the cap directly, so Continue need not trigger another assessment.
    for flag, label, style, color in [
        ("True", r"Continue  ($D\geq m+2$)", "o-", "#377eb7"),
        ("False", r"Lock  ($D=m+1$)", "s--", "#dd714c"),
    ]:
        group = sorted((r for r in rows if r["cell"] == cell and r["reassess"] == flag),
                       key=lambda r: int(r["m"]))
        xs = [int(r["m"]) for r in group]
        assert xs == list(range(1, 14))
        ys = [100 * int(r["hits"]) / int(r["n"]) for r in group]
        ax.plot(xs, ys, style, color=color, label=label, lw=1.06,
                markersize=3.7 if flag == "True" else 3.2, mec="white", mew=.48)
axes[0].set_ylabel(r"$L_{15}\geq m+2$  (%)", size=8.5, labelpad=1.6)
fig.text(.52, .025, r"Observed draft length $m$", ha="center", fontsize=8.6)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
           bbox_to_anchor=(.52, 1.013), frameon=False, handlelength=2.4,
           columnspacing=2.5, handletextpad=.4, fontsize=8.5)
fig.savefig(ROOT / "DraftLatch_Decision_Audit.pdf", metadata={"CreationDate": None, "ModDate": None})
