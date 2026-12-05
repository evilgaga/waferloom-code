"""Fig. 8: extracted point against the best enumerated point, SpMV on 8x8, f32.
Gap = (extracted - enumerated) / enumerated cycles, negative = extracted faster.
plaw6 / plaw24: CS-3, batch4b G1 (5,903 vs 6,688; 11,204 vs 11,846), model = calibrated model of that batch.
west0497 / dwt_512 / gre_512: model only (batch15 designs, cost_dag.predict: 5,387/7,640, 9,347/13,920,
3,252/5,812, no reordering); CS-3 runs pending (batch15).

Self-contained: needs only Python 3 with matplotlib and numpy (pip install matplotlib numpy); the data are the
lists below, so editing a number and re-running is enough.  Run from the directory where the figure should land:
    python3 plot_fig8_search.py            -> fig8_search.pdf (used by the paper), fig8_search.svg, fig8_search.png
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

mats = ["plaw6", "plaw24", "west0497", "dwt_512", "gre_512"]
sil = [(5903, 6688), (11204, 11846), None, None, None]
mod = [-10.4, -7.7, 100 * (5387 / 7640 - 1), 100 * (9347 / 13920 - 1), 100 * (3252 / 5812 - 1)]
BLUE, ORANGE = "#0072B2", "#D55E00"

fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.axhspan(-0.9, 0.9, color="#e9e9e9", lw=0, zorder=0)
ax.axhline(0, color="#555555", lw=0.7, zorder=1)
for i, s in enumerate(sil):
    if s:
        g = 100 * (s[0] / s[1] - 1)
        ax.bar(i, g, width=0.66, color=BLUE, zorder=2, label="CS-3" if i == 0 else None)
        ax.text(i, g / 2, f"{g:+.1f}%".replace("-", "\u2212"), ha="center", va="center", fontsize=6.5, color="white")
    else:
        ax.text(i, -1.5, "CS-3\npending", ha="center", va="top", fontsize=6.5, color="#888888")
ax.plot(range(5), mod, "o", mfc="white", mec=ORANGE, mew=1.1, ms=5, zorder=4, label="model")
for i in range(2, 5):
    ax.text(i + 0.12, mod[i], f"{mod[i]:+.0f}%".replace("-", "\u2212"), ha="left", va="center", fontsize=6.5, color=ORANGE)
ax.axvline(1.5, color="#bbbbbb", lw=0.6, ls=(0, (2, 2)))
ax.text(0.5, 3.2, "synthetic", ha="center", fontsize=6.5, color="#555555")
ax.text(3, 3.2, "SuiteSparse", ha="center", fontsize=6.5, color="#555555")
ax.set_xticks(range(5)); ax.set_xticklabels(mats)
ax.tick_params(axis="x", length=0)
ax.set_ylim(-50, 6)
ax.set_ylabel("Extracted vs. enumerated (%)")
ax.legend(loc="lower left", fontsize=6.5, frameon=False, handletextpad=0.3, borderaxespad=0.1)
fig.savefig("fig8_search.svg"); fig.savefig("fig8_search.pdf"); fig.savefig("fig8_search.png")
print([round(m, 1) for m in mod])
