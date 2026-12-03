import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
"""3D/2.5D family with the color/routing budget: blocked vs interleaved layer layout."""
import math
from schedule_v4 import *

def run(gamma):
    hw = HW(gamma=gamma)
    print(f"=== gamma = {gamma} ===")
    for (m, k, n, N) in ((4096, 4096, 4096, 512), (4096, 4096, 4096, 720), (1024, 1024, 1024, 128), (16384, 16384, 16384, 720)):
        base = analytic_circulation_cost(N, N, N, 1, 1, 1, 1, "interleave", "interleave", m, k, n, hw)
        two_d_words = k * (m + n) / N + m * n / (N * N)
        print(f" GEMM {m}^3 on {N}^2 PEs: 2D MeshGEMM makespan {base['cost']:.0f}, util {100*base['util']:.1f}%, I/O {two_d_words:.0f} words/PE")
        feas, infeas = [], []
        for layout in ("blocked", "interleaved"):
            for c_r in (1, 2, 4, 8, 16):
                for c_c in (1, 2, 4, 8, 16):
                    if c_r * c_c == 1: continue
                    for inl in ("local", "circ"):
                        r = analytic_3d_cost(N, N, c_r, c_c, inl, m, k, n, hw, layout=layout)
                        if r["cost"] == math.inf: continue
                        tag = f"c={c_r*c_c:3d} ({c_r}x{c_c}) {inl:5s} {layout:11s}"
                        (feas if (r["mem_ok"] and r["colors_ok"]) else infeas).append((tag, r))
        # show what the color budget killed
        killed = [(t, r) for t, r in infeas if r["mem_ok"] and not r["colors_ok"]]
        if killed:
            bk = min(killed, key=lambda x: x[1]["cost"])
            print(f"   color budget rejects {len(killed)} memory-feasible configs; fastest rejected: {bk[0]} colors={bk[1]['colors']} (makespan {bk[1]['cost']:.0f})")
        for label, pick in (("fastest feasible", min(feas, key=lambda x: x[1]["cost"])),
                            ("lowest-I/O feasible", min(feas, key=lambda x: x[1]["comm_words"]))):
            t, r = pick
            print(f"   {label:20s} {t}  makespan {r['cost']:9.0f} ({base['cost']/r['cost']:.2f}x)  util {100*r['util']:5.1f}%  "
                  f"colors {r['colors']:2d} phases {r['phases']}  I/O {r['comm_words']:7.0f} (bound {r['cosma_bound']:.0f}, x{r['comm_words']/r['cosma_bound']:.2f})")
        print()

run(1.5); run(0.5)
