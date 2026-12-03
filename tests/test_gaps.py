import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
"""Filling the coverage gaps: (1) dist-GEMM-T via a per-step reduce primitive, (2) grid transpose
with the congestion model, (3) allreduce family beyond reduce+bcast / ring."""
import math
from schedule_v4 import *
import collectives as C
hw = HW(gamma=1.5)

print("(1) dist-GEMM-T (per-step reduce) vs transpose-then-MeshGEMM, C = A B^T")
print("   verifier:", verify_gemm_t(8, 8), verify_gemm_t(16, 64))
for (m, k, n, N) in ((4096, 4096, 4096, 512), (4096, 128, 4096, 64), (4096, 128, 4096, 128), (4096, 1024, 4096, 256), (1024, 1024, 1024, 128)):
    g = analytic_gemm_t_cost(N, N, m, k, n, hw)
    t = analytic_transpose_then_gemm_cost(N, m, k, n, hw)
    if g["cost"] == math.inf:
        print(f"   {m}x{k}x{n} on {N}^2: dist-GEMM-T infeasible ({g['why']}); transpose+MeshGEMM {t['cost']:.0f}"); continue
    print(f"   {m}x{k}x{n} on {N}^2: dist-GEMM-T {g['cost']:9.0f} (comm {g['comm']:8.0f}, mem {g['mem']:6.0f}{'' if g['mem_ok'] else '!'}) | "
          f"transpose+MeshGEMM {t['cost']:9.0f} (transpose {t['transpose']:7.0f}, comm {t['comm']:8.0f}) | ratio {t['cost']/g['cost']:.2f}")
print()
print("(2) grid transpose cost, congestion model (XY routing, most loaded link carries (N-1) tiles)")
for N, tile in ((16, 256), (64, 64), (128, 16), (512, 64)):
    print(f"   N={N:3d} tile={tile:4d} words: {C.transpose_grid(N, tile):9.0f} cycles  (bisection-style term (N-1)*tile = {(N-1)*tile}, old 'diag' formula ~ {2*N + tile*N:.0f})")
print()
print("(3) allreduce family: best pattern per (P, B)")
print(f"   {'P':>4s} {'B':>6s} | {'reduce+bcast':>12s} {'ring':>9s} {'rs+ag':>9s} {'chunked':>9s} | best")
for P in (16, 64, 256):
    for B in (4, 64, 1024, 16384):
        best, c = C.allreduce_best(P, B)
        print(f"   {P:4d} {B:6d} | {c['reduce+bcast']:12.0f} {c['ring']:9.0f} {c['rs+ag']:9.0f} {c['chunked-trees']:9.0f} | {best}")
