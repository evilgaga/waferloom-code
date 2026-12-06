"""Fig. 9: measured cycles against model cycles for every Table 4 setting the model prices.
Model = the cost_dag.predict value of the reported design (topk.json of batch13/19, SpMM from batch19; Cholesky n=128 from
experiments/fit_unified.json; apps: cost_dag.predict over all T steps of the code batch21 measured, measured = batch21).  Measured = Table 4 "ours"
(kernels: CS-3; apps: SDK 2.10 simulator).

Self-contained: needs only Python 3 with matplotlib and numpy (pip install matplotlib numpy); the data are the
lists below, so editing a number and re-running is enough.  Run from the directory where the figure should land:
    python3 plot_fig9_model.py            -> fig9_model.pdf (used by the paper), fig9_model.svg, fig9_model.png
"""
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                 "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                 "xtick.direction": "out", "ytick.direction": "out", "svg.fonttype": "none",
                 "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400})

# (group, setting, model cycles, measured cycles)
K = [
 ("Cholesky", "n=64", 57608, 60533), ("Cholesky", "n=128", 169887, 173691),
 ("LU", "n=64", 50575, 51852), ("LU", "n=128", 166802, 177134),
 ("GEMV", "8x8, 64", 299.48, 220), ("GEMV", "8x8, 256", 631.68, 604), ("GEMV", "16x16, 256", 458.92, 351),
 ("SpMV", "plaw12", 6622, 6978), ("SpMV", "d05", 10476, 10411), ("SpMV", "R-MAT", 5902, 6243),
 ("SpMV", "west0497", 2341, 2114), ("SpMV", "dwt_512", 3829, 3700), ("SpMV", "4x4, plaw12", 10329, 10439),
 ("SpMM", "d05, N=8", 16520, 14967), ("SpMM", "d05, N=32", 26516, 18376),
 ("SpMM", "plaw12, N=8", 9205, 8900), ("SpMM", "plaw12, N=32", 15021, 12782),
]
A = [
 ("Heat", "4x6, 2x2", 18066, 14894), ("Heat", "8x8, 4x4", 27750, 18043), ("Heat", "8x8, 8x8", 57648, 36002),
 ("Gray-Scott", "2x2, 4x4", 40183, 19410), ("Gray-Scott", "4x4, 4x4", 40183, 20290), ("Gray-Scott", "4x4, 8x8", 102642, 50970),
 ("SWE", "8x8, 1x1", 64760, 30061), ("SWE", "2x2, 4x4", 110306, 73285), ("SWE", "8x8, 4x4", 128306, 87210),
]

fig, ax = plt.subplots(figsize=(3.5, 2.5))
lo, hi = 150, 4e5
ax.axhspan(1 / 1.1, 1.1, color="#e9e9e9", lw=0, zorder=0)
ax.axhline(1, color="#555555", lw=0.7, zorder=1)
style = {"Cholesky": ("o", "#0072B2"), "LU": ("s", "#009E73"), "GEMV": ("^", "#E69F00"),
         "SpMV": ("D", "#CC79A7"), "SpMM": ("v", "#56B4E9")}
for g, (mk, c) in style.items():
    pts = [(m, x / m) for gg, s_, m, x in K if gg == g]
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker=mk, s=20, color=c, edgecolor="white",
               linewidth=0.4, zorder=3, label=g)
amk = {"Heat": "o", "Gray-Scott": "s", "SWE": "^"}
for g, mk in amk.items():
    pts = [(m, x / m) for gg, s_, m, x in A if gg == g]
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker=mk, s=20, facecolor="white",
               edgecolor="#B03A2E", linewidth=0.9, zorder=3, label=g)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(lo, hi); ax.set_ylim(0.4, 1.6)
ax.set_yticks([0.4, 0.5, 0.7, 1, 1.4]); ax.set_yticklabels(["0.4", "0.5", "0.7", "1", "1.4"])
ax.minorticks_off()
ax.set_xlabel("Model cycles"); ax.set_ylabel("Measured / model")
ax.text(2.2e5, 1.11, "\u00b110%", fontsize=6.5, color="#777777", va="bottom", ha="center")
h, l = ax.get_legend_handles_labels()
l1 = ax.legend(h[:5], l[:5], title="Kernels (CS-3)", loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=6.5, title_fontsize=6.5,
               frameon=False, handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)
l1._legend_box.align = "left"
ax.add_artist(l1)
l2 = ax.legend(h[5:], l[5:], title="Applications (sim.)", loc="upper left", fontsize=6.5, title_fontsize=6.5,
               frameon=False, handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1, bbox_to_anchor=(1.02, 0.42))
l2._legend_box.align = "left"
fig.savefig("fig9_model.svg"); fig.savefig("fig9_model.pdf"); fig.savefig("fig9_model.png")
