"""paper/make_fig6.py -- draws paper/fig/fig6_scaling.pdf and .png (Section 7.1, the amortisation curve).
One column wide (240 pt), 9 pt text, muted palette of make_fig1.py / make_fig4.py.
Content: the ratio generated / official hand-written cycles against the problem size n, log x axis.
Cholesky has three CS-3 points (batch2 unrolled carrier for n=64 and n=128, batch2b role carrier for n=256,
official csl-examples Cholesky with the timing patch on the same machine and window).  GEMM has one point
(batch3 unrolled carrier n=64 against the official GEMM).  The queued points, Cholesky n=512
(role_chol_8x8_512) and GEMM n=128 (role_gemm_8x8_128_stagger against the official 144,952), are open markers
drawn at ratio 1 with no vertical meaning.
    python paper/make_fig6.py
Sources: reports/WaferLoom_results_20261128_en.xlsx (Performance sheet), experiments/RUN_QUEUE.md section 1."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fig", "fig6_scaling")

# CS-3, 8x8 PEs, f32, on-chip tsc window; official csl-examples with the timing patch, same machine and window.
chol_n = [64, 128, 256]
chol_ours = [68444, 200746, 813996]          # batch2 (unrolled, taskproto), batch2, batch2b (role, author-patched build)
chol_off = [32595, 173476, 981359]           # official Cholesky, batch2 baselines ledger
gemm_n = [64]
gemm_ours = [25173]                          # batch3 B4, unrolled carrier, two runs identical
gemm_off = [28582]                           # official GEMM, batch3 baselines ledger
chol_queued_n = [512]                        # role_chol_8x8_512 (RUN_QUEUE section 4, B3)
gemm_queued_n = [128]                        # role_gemm_8x8_128_stagger (batch4 G2) vs official 144,952

BLUE, ORANGE, DARK = "#1f4e9c", "#b5651d", "#2b2b2b"
PT = 1 / 72
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 9, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(240 * PT, 150 * PT))
ax.axhline(1.0, color="#9a9a9a", lw=0.6, ls=(0, (3, 2)), zorder=1)
ax.plot(chol_n, [o / b for o, b in zip(chol_ours, chol_off)], "-o", color=BLUE, lw=1.0, ms=4.5, label="Cholesky", zorder=3)
ax.plot(gemm_n, [o / b for o, b in zip(gemm_ours, gemm_off)], "s", color=ORANGE, ms=4.5, label="GEMM", zorder=3)
ax.plot(chol_queued_n, [1.0], "o", mfc="white", mec=BLUE, ms=4.5, mew=0.9, zorder=3)
ax.plot(gemm_queued_n, [1.0], "s", mfc="white", mec=ORANGE, ms=4.5, mew=0.9, zorder=3)
for n, o, b in zip(chol_n, chol_ours, chol_off):
    ax.annotate(f"{o / b:.2f}", (n, o / b), xytext=(4, 4), textcoords="offset points", fontsize=8, color=BLUE)
ax.annotate(f"{gemm_ours[0] / gemm_off[0]:.2f}", (64, gemm_ours[0] / gemm_off[0]), xytext=(4, -10), textcoords="offset points", fontsize=8, color=ORANGE)
ax.annotate("queued", (512, 1.0), xytext=(-4, 6), textcoords="offset points", fontsize=8, color="#555", ha="right")
ax.set_xscale("log", base=2)
ax.set_xticks([64, 128, 256, 512])
ax.set_xticklabels(["64", "128", "256", "512"])
ax.set_xlim(52, 640)
ax.set_ylim(0.6, 2.35)
ax.set_xlabel("n (matrix order, 8×8 PEs, f32)")
ax.set_ylabel("generated / official cycles")
ax.legend(frameon=False, loc="upper right", handlelength=1.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=200)
print("wrote", OUT + ".pdf", OUT + ".png")
