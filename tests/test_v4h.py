import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
"""3D / 2.5D family vs 2D (MeshGEMM) on the WSE memory budget.  gamma = 1.5 (IPSJ 2026
calibration) and, for reference, 0.5 (peak)."""
import math
from schedule_v4 import *

def run(gamma):
    hw = HW(gamma=gamma)
    print(f"=== gamma = {gamma} cycles/flop ===")
    for (m, k, n, N) in ((4096, 4096, 4096, 512), (4096, 4096, 4096, 720), (1024, 1024, 1024, 128), (16384, 16384, 16384, 720)):
        print(f" GEMM {m}x{k}x{n} on {N}x{N} PEs")
        base = analytic_circulation_cost(N, N, N, 1, 1, 1, 1, "interleave", "interleave", m, k, n, hw)
        two_d_words = k * (m + n) / N + m * n / (N * N)
        print(f"   {'scheme':32s} {'makespan':>10s} {'comm':>9s} {'cross-rs':>9s} {'mem/PE':>7s} {'util':>6s} {'words/PE':>9s}  (COSMA bound {base and analytic_3d_cost(N, N, 1, 1, 'local', m, k, n, hw)['cosma_bound']:.0f})")
        print(f"   {'2D MeshGEMM (c=1)':32s} {base['cost']:10.0f} {base['comm']:9.0f} {0:9.0f} {base['mem']:7.0f}{'' if base['mem_ok'] else '!'} {100*base['util']:5.1f}% {two_d_words:9.0f}")
        best = None
        for c_r in (1, 2, 4, 8, 16):
            for c_c in (1, 2, 4, 8, 16):
                c = c_r * c_c
                if c == 1: continue
                for inl in ("local", "circ"):
                    r = analytic_3d_cost(N, N, c_r, c_c, inl, m, k, n, hw)
                    if r["cost"] == math.inf: continue
                    tag = f"3D c={c:3d} ({c_r}x{c_c}) {inl}"
                    ok = r["mem_ok"]
                    if ok and (best is None or r["cost"] < best[1]["cost"]): best = (tag, r)
                    if False:
                        print(f"   {tag:32s} {r['cost']:10.0f} {r['comm']:9.0f} {r['cross']:9.0f} {r['mem']:7.0f}{'' if ok else '!'} {100*r['util']:5.1f}% {r['comm_words']:9.0f}")
        # also the best over ALL (incl. memory-infeasible) and the I/O-minimal feasible
        feas = []
        for c_r in (1, 2, 4, 8, 16):
            for c_c in (1, 2, 4, 8, 16):
                if c_r * c_c == 1: continue
                for inl in ("local", "circ"):
                    r = analytic_3d_cost(N, N, c_r, c_c, inl, m, k, n, hw)
                    if r["cost"] < math.inf and r["mem_ok"]:
                        feas.append((f"3D c={c_r*c_c:3d} ({c_r}x{c_c}) {inl}", r))
        if feas:
            fast = min(feas, key=lambda x: x[1]["cost"]); lowio = min(feas, key=lambda x: x[1]["comm_words"])
            for label, (tag, r) in (("fastest feasible", fast), ("lowest-I/O feasible", lowio)):
                print(f"   {label:22s} {tag:26s} makespan {r['cost']:9.0f} ({base['cost']/r['cost']:.2f}x vs 2D)  "
                      f"util {100*r['util']:5.1f}%  mem {r['mem']:6.0f}  I/O words/PE {r['comm_words']:7.0f}  "
                      f"(2D {two_d_words:.0f}, COSMA bound {r['cosma_bound']:.0f}, ratio to bound {r['comm_words']/r['cosma_bound']:.2f})")
        print()

run(1.5)
run(0.5)
