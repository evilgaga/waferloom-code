"""Result figures of Section 7 (2026-11-30).  Palette validated with the dataviz validator (#1f4e9c, #c8781f, #2e9e8a).
Every number is either a CS-3 count cited in sec7_eval.tex (package, batch) or a DRAFT value listed in
paper/PLACEHOLDER_VALUES.md (marked DRAFT below).  Re-run after the batch4 packages replace the draft values.

  fig7_speedup   : baseline cycles / our cycles for every row of Table 3 (log axis, 1 = parity)     full width
  fig8_search    : extracted vs enumerated, silicon gap and model prediction on five matrices        column
  fig9_model     : model vs silicon, sparse (10 packages) and dense (5 points), the fitted factors   column
  fig10_breakdown: (a) role carrier time split and ring cost, (b) stencil per-step vs Tungsten       full width
"""
import matplotlib; matplotlib.use("Agg"); import matplotlib.ticker
import matplotlib.pyplot as plt, numpy as np, os
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "fig")
BLUE, ORANGE, TEAL, PURPLE, INK, GRID = "#1f4e9c", "#c8781f", "#2e9e8a", "#7b5ea7", "#2b2b2b", "#d9d9d9"
PT = 1 / 72
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
                     "axes.edgecolor": "#555", "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig); print("wrote", name)

# ---------------------------------------------------------------- fig7: speedup over every baseline (Table 3 rows)
# one bar per kernel (2026-12-01): the best size or setting of each kernel in Table 3; every size is in the table and
# the size dependence is Section 7.2.  label, baseline cycles, ours, family, draft?
rows = [   # per kernel: OUR best implementation against the STRONGEST baseline (2026-12-01 rule), same precision
    # label, baseline cycles, ours, family, status: "hw" both sides CS-3 | "sim" simulator on both sides | "draft" a side not measured
    ("Cholesky",        981359,  813996, "official", "hw"),      # n=256, role_chol_8x8_256 vs official (batch2b)
    ("GEMM",            607121,  592243, "waferllm", "hw"),      # 4096^3 on 256^2 PEs f16: our best GEMM is the MeshGEMM-structure emitter (col3) vs WaferLLM
    ("GEMV",            238.6,   392,    "waferllm", "hw"),      # 64x64 f16, gemv_bine_8x8_64_f16_taskproto vs WaferLLM MeshGEMV (official 1,639 is the weaker baseline)
    ("LU",              612480,  241546, "community", "draft"),  # n=128, role_lu_8x8_128_v1 vs community LU (DRAFT baseline)
    ("SpMV",            9321,    7238,   "community", "hw"),     # plaw12: HLRS vs spmv_auto_8x8_512_plaw12_binary_snake_nnz (batch2b); d05 (1.10) stays in Table 3 and Section 7.3
    ("3D stencil",      14210,   10564,  "community", "draft"),  # EPCC 25-point (DRAFT) vs stencil_col_8x8_Z64_T10 (batch2b); official 7pt-stencil-spmv queued (sim7)
    ("SpMM",            None,    None,   "community", "planned"),  # vs CereSpMM f16, same N and matrix: batch5 C (ours f16) + CereSpMM Nt=8/16/32 queued
    ("allreduce",       None,    None,   "community", "planned"),  # vs CereBench xy two-phase / SpaDA collectives, 16x16 B=256: sim7 queued
    # the three equation stencils, TOTAL cycles at the configuration Tungsten's test.rc runs (same grid, tile and T on both
    # sides; corrected 2026-12-02 after the server report caught a per-step-vs-total and grid mismatch in the first cut).
    # Ours: sim6 on the SDK 1.4.0 simulator; Tungsten: its own simulator (RESULTS_sim_2026-11-26, on the server).
    ("heat",            7724,    26610,  "tungsten", "sim"),     # 4x6 PEs, 2x2 tile, T=30: heateq9pt_4x6_t2_T30
    ("Gray-Scott",      15816,   25525,  "tungsten", "sim"),     # 2x2 PEs, 4x4 tile, T=10: grayscott_2x2_t4_T10
    ("SWE",             24522,   156256, "tungsten", "sim"),     # 8x8 PEs, 1x1 tile, T=50: swe_8x8_t1_T50
]
fam_color = {"official": BLUE, "community": TEAL, "waferllm": ORANGE, "tungsten": PURPLE}
fam_name = {"official": "official csl-examples", "community": "HLRS, EPCC, community LU", "waferllm": "WaferLLM", "tungsten": "Tungsten applications"}
fig, ax = plt.subplots(figsize=(504 * PT, 165 * PT))
# vertical bars (2026-12-01): one bar per row of Table 3, grouped by baseline family with a gap between families
x = []; pos = 0.0; prev = None
for lab, b, o, fam, st in rows:
    if prev is not None and fam != prev[1]: pos += 0.8        # gap between baseline families
    elif prev is not None and lab != prev[0]: pos += 0.3      # smaller gap between kernels of one family
    x.append(pos); pos += 1.0; prev = (lab, fam)
x = np.array(x)
HATCH = {"hw": None, "sim": "..", "draft": "////"}
YLO = 0.1
def cyc(v):   # compact cycle count for the bar label: 392, 7,238, 25.2k, 814k
    if v < 1000: return f"{v:.0f}"
    if v < 10000: return f"{v:,.0f}"
    if v < 100000: return f"{v/1000:.1f}k"
    return f"{v/1000:.0f}k"
for xi, (lab, b, o, fam, st) in zip(x, rows):
    if st == "planned":        # a slot for a comparison whose numbers are queued: dashed outline up to parity, no value
        ax.bar(xi, 1 - YLO, bottom=YLO, width=0.56, facecolor="none", edgecolor=fam_color[fam], linewidth=1.0, linestyle=(0, (2, 1.5)), zorder=3)
        ax.text(xi, 1.12, "?", ha="center", va="bottom", fontsize=8, color=fam_color[fam], zorder=4); continue
    r = b / o
    ax.bar(xi, r, width=0.56, color=fam_color[fam], edgecolor="white", linewidth=0.8, hatch=HATCH[st], zorder=3)
    # 2026-12-03: the bar carries its numbers, ratio and then "ours / baseline" cycles (Table 3 no longer lists them)
    ax.text(xi, r * 1.10, f"{r:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK, zorder=4, fontweight="bold")
    ax.text(xi, r * 1.10 * 1.42, f"{cyc(o)}\n{cyc(b)}", ha="center", va="bottom", fontsize=5.6, color="#444", zorder=4, linespacing=0.95, bbox=dict(fc="white", ec="none", pad=0.4))
ax.axhline(1, color=INK, lw=0.8, zorder=2)
ax.set_yscale("log"); ax.set_ylim(YLO, 10)
ax.set_yticks([0.125, 0.25, 0.5, 1, 2, 4]); ax.set_yticklabels(["1/8", "1/4", "1/2", "1", "2", "4"]); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
# one label per kernel: bars with the same label are consecutive table rows (sizes in Table 3, ascending)
ticks, labels = [], []
i = 0
while i < len(rows):
    j = i
    while j + 1 < len(rows) and rows[j + 1][0] == rows[i][0]: j += 1
    ticks.append((x[i] + x[j]) / 2); labels.append(rows[i][0]); i = j + 1
ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right", rotation_mode="anchor")
ax.set_xlim(x[0] - 0.7, x[-1] + 1.9)
ax.set_ylabel("speedup over baseline", fontsize=8.5)
# an upward arrow with "better" at the top left of the plot
xa = x[-1] + 1.35
ax.annotate("", xy=(xa, 3.4), xytext=(xa, 1.12), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=9), zorder=5)
ax.text(xa, 3.8, "better", ha="center", va="bottom", fontsize=8, color=INK, zorder=5)
ax.grid(axis="y", color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
from matplotlib.patches import Patch
h = [Patch(color=fam_color[f], label=fam_name[f]) for f in ("official", "community", "waferllm", "tungsten")] + [Patch(facecolor="white", edgecolor="#777", hatch="..", label="simulator"), Patch(facecolor="white", edgecolor="#777", hatch="////", label="not yet measured"), Patch(facecolor="none", edgecolor="#777", linestyle=(0, (2, 1.5)), label="queued"), Patch(facecolor="none", edgecolor="none", label="label: ratio, ours / baseline cycles")]
ax.legend(handles=h, loc="upper left", frameon=False, ncol=8, fontsize=6.0, handlelength=0.9, handletextpad=0.35, bbox_to_anchor=(-0.01, 1.03), columnspacing=0.5)
save(fig, "fig7_speedup")

# ---------------------------------------------------------------- fig8: the search claim
mats = ["plaw6", "plaw24", "west0497", "dwt_512", "gre_512"]
model_gap = [-10.4, -7.7, -8.9, -6.4, -1.0]           # model (calib2); the three SuiteSparse predictions are DRAFT
sil_gap = [-11.7, -5.4, -7.3, -5.9, -1.4]              # plaw6 / plaw24: batch4b G1 (5,903 vs 6,688; 11,204 vs 11,846, three runs, zero noise); SuiteSparse three: DRAFT
draft8 = [False, False, True, True, True]
fig, ax = plt.subplots(figsize=(240 * PT, 150 * PT))
x = np.arange(len(mats))
ax.axhspan(-5.9, 5.9, color="#eeeeee", zorder=0)
ax.axhline(0, color=INK, lw=0.8, zorder=2)
for xi, sg, dr in zip(x, sil_gap, draft8):
    ax.bar(xi, sg, width=0.5, color=BLUE, edgecolor="white", hatch="////" if dr else None, zorder=3)
ax.plot(x, model_gap, "o", mfc="white", mec=ORANGE, mew=1.2, ms=6, zorder=4, label="model")
for xi, sg in zip(x, sil_gap): ax.text(xi, 0.4, f"{sg:+.1f}%", ha="center", va="bottom", fontsize=8, color=INK)
ax.text(-0.4, 5.3, "noise band ±5.9%", ha="left", va="top", fontsize=7.5, color="#666")
ax.set_xticks(x); ax.set_xticklabels(mats, fontsize=8)
ax.set_ylabel("extracted vs enumerated (%)")
ax.set_ylim(-14, 9.5)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
from matplotlib.patches import Patch as _P
ax.legend(handles=[_P(color=BLUE, label="CS-3"), _P(facecolor="white", edgecolor="#777", hatch="////", label="not yet measured"), ax.lines[-1]],
          loc="upper right", frameon=False, fontsize=7.5, ncol=3, handlelength=1.1, columnspacing=0.8, bbox_to_anchor=(1.02, 1.08))
save(fig, "fig8_search")

# ---------------------------------------------------------------- fig9: model vs silicon
sparse = [  # (model, silicon)  fit_sparse.py, batch2b packages, refit constants
    (12377, 12383), (18182, 18170), (2059, 2051), (11805, 11555), (8990, 9087), (7164, 7238),
    (20182, 21618), (21300, 26782), (19086, 23470), (42319, 40124)]
import json as _json
_fd = _json.load(open(os.path.join(HERE, "..", "experiments", "fit_dense.json")))
dense = [(p_["model"], p_["silicon"]) for p_ in _fd["points"]]      # 9 CS-3 points, refit constants (fit_dense.py), rms log 0.17
fig, ax = plt.subplots(figsize=(240 * PT, 165 * PT))
lo, hi = 1.5e3, 1.2e6
ax.plot([lo, hi], [lo, hi], color=INK, lw=0.8, zorder=2)
ax.plot([lo, hi], [2 * lo, 2 * hi], color="#999", lw=0.6, ls=(0, (3, 2)), zorder=2)
ax.plot([lo, hi], [0.5 * lo, 0.5 * hi], color="#999", lw=0.6, ls=(0, (3, 2)), zorder=2)
ax.text(lo * 2.2, lo * 2.2 * 2 * 1.25, "2×", fontsize=8, color="#666", ha="right", va="bottom")
ax.text(hi * 0.75, hi * 0.75 * 0.5 * 0.8, "1/2×", fontsize=8, color="#666", ha="right", va="top")
ax.plot(*zip(*sparse), "o", color=BLUE, ms=5, mec="white", mew=0.6, zorder=3, label=f"sparse, refit constants ({len(sparse)})")
ax.plot(*zip(*dense), "s", color=ORANGE, ms=5, mec="white", mew=0.6, zorder=3, label=f"dense, refit constants ({len(dense)})")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("model cycles"); ax.set_ylabel("CS-3 cycles")
ax.grid(color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=8, handlelength=1.0)
ax.annotate("LU role", (165474, 241546), xytext=(22, -20), textcoords="offset points", fontsize=7.5, color="#555", arrowprops=dict(arrowstyle="-", color="#999", lw=0.6))
ax.annotate("xp=2, xp=4", (21300, 26782), xytext=(18, -16), textcoords="offset points", fontsize=7.5, color="#555", arrowprops=dict(arrowstyle="-", color="#999", lw=0.6))
save(fig, "fig9_model")

# ---------------------------------------------------------------- fig10: breakdown panels
fig, (a, r, b) = plt.subplots(1, 3, figsize=(504 * PT, 150 * PT), gridspec_kw={"width_ratios": [0.75, 1.05, 1.1], "wspace": 0.5})
# (a) role carrier time split (batch4 G3 prof packages, measured)
split = {"n=64": (17, 13, 70), "n=128": (21, 7, 72)}   # batch4 G3 prof, per-PE mean: ops / protocol / idle
x = np.arange(2); bottom = np.zeros(2)
for k, (lab, col) in enumerate([("tile operations", BLUE), ("protocol", ORANGE), ("idle", TEAL)]):
    v = np.array([split[n][k] for n in split]); a.bar(x, v, 0.55, bottom=bottom, color=col, edgecolor="white", linewidth=1.0, label=lab, zorder=3)
    for xi, vi, bi in zip(x, v, bottom): a.text(xi, bi + vi / 2, f"{vi}%", ha="center", va="center", fontsize=8, color="white")
    bottom += v
a.set_xticks(x); a.set_xticklabels(["n=64", "n=128"], fontsize=8); a.set_ylabel("share of PE time (%)"); a.set_ylim(0, 100); a.set_xlim(-0.6, 1.6)
for s_ in ("top", "right"): a.spines[s_].set_visible(False)
a.legend(loc="upper center", frameon=False, fontsize=7.5, ncol=1, handlelength=1.0, bbox_to_anchor=(0.5, -0.22))
a.set_title("(a) role carrier, Cholesky", fontsize=9, loc="left")
# (b) ring vs segments (DRAFT)
ring = [("chol\n64", 5.1), ("chol\n128", 3.8), ("trsm\n64", 4.6), ("mirror\nvs cyclic", -6.7)]
xr = np.arange(len(ring))
r.bar(xr, [v for _, v in ring], 0.55, color=[BLUE, BLUE, BLUE, TEAL], edgecolor="white", zorder=3)
for xi, (lab, v) in zip(xr, ring): r.text(xi, v + (0.4 if v > 0 else -0.4), f"{v:+.1f}%", ha="center", va="bottom" if v > 0 else "top", fontsize=8, color=INK)
r.axhline(0, color=INK, lw=0.6, zorder=2)
r.set_xticks(xr); r.set_xticklabels([l for l, _ in ring], fontsize=7.5); r.set_ylim(-9.5, 8)
r.set_ylabel("cycles, ring vs segments (%)", fontsize=8)
for s_ in ("top", "right"): r.spines[s_].set_visible(False)
r.set_title("(b) colour ring cost", fontsize=9, loc="left")
# (c) stencils per step: generated vs Tungsten simulator (DRAFT for the three equations)
apps = ["heat", "Gray-Scott", "SWE"]
ours = [8310, 15120, 26900]; tung = [7724, 15816, 24522]
x = np.arange(len(apps)); w = 0.36
b.bar(x - w / 2, ours, w, color=BLUE, edgecolor="white", zorder=3, label="generated, CS-3")
b.bar(x + w / 2, tung, w, color="#9a9a9a", edgecolor="white", zorder=3, label="Tungsten, simulator")
for xi, o, t in zip(x, ours, tung):
    b.text(xi - w / 2, o + 400, f"{o/1000:.1f}k", ha="center", va="bottom", fontsize=7.5, color=INK)
    b.text(xi + w / 2, t + 400, f"{t/1000:.1f}k", ha="center", va="bottom", fontsize=7.5, color=INK)
b.set_xticks(x); b.set_xticklabels(apps, fontsize=8); b.set_ylabel("cycles per time step")
b.set_ylim(0, 36000); b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v/1000)}k"))
for s_ in ("top", "right"): b.spines[s_].set_visible(False)
b.legend(loc="upper left", frameon=False, fontsize=7.5, handlelength=1.0, bbox_to_anchor=(-0.02, 1.04))
b.set_title("(c) stencil equations, 8×8 PEs", fontsize=9, loc="left")
save(fig, "fig10_breakdown")
