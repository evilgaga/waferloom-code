import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
"""L1 / L2 with three metrics: makespan (cycles), PE-cycles, utilization."""
import math
from schedule_v4 import *
hw = HW()
def row(label, r):
    return (f"   {label:30s} makespan={r['cost']:10.0f}  PE·cycles={r['pe_cycles']:9.3g}  util={100*r['util']:5.1f}%  "
            f"steps={r['steps']:5d} mem={r['mem']:6.0f}{'' if r['mem_ok'] else '!'}")

print("L1  square groups: Cannon vs MeshGEMM (unified form d=1, sigma=1), fp32 gamma=0.5")
for (m, k, n) in ((4096, 4096, 4096), (16384, 16384, 16384)):
    print(f" GEMM {m}^3")
    for N in (128, 256, 512, 720):
        for pl in ("identity", "interleave"):
            r = analytic_circulation_cost(N, N, N, 1, 1, 1, 1, pl, pl, m, k, n, hw)
            print(row(f"N={N:3d} {'Cannon  ' if pl=='identity' else 'MeshGEMM'}", r))
print()
print("L2  non-square groups, GEMM 4096^3: lcm scheme vs best circulation (K in {w, h, lcm}, d in {1,2,4}, sigma=1, interleave)")
for (h, w) in ((480, 720), (512, 720), (540, 720), (600, 720), (660, 720), (360, 720), (256, 512)):
    L = analytic_lcm_cost(h, w, 4096, 4096, 4096, hw)
    best = None
    for K in sorted({w, h, math.lcm(h, w)}):
        for d in (1, 2, 4):
            if K % d or K // d < max(h, w) and K // d < 1: continue
            # validity for the circulation form: bijection/fold on both axes needs K/d >= 1; replication (K/d < N)
            # is verified only for the symmetric skew=sigma=d setting -- keep to that
            r = analytic_circulation_cost(h, w, K, d, d, d, d, "interleave", "interleave", 4096, 4096, 4096, hw)
            if not r["mem_ok"]: continue
            # same validity rule as the family: K/d >= max(h,w) unless replication of the square kind (h==w)
            if K // d < max(h, w) and h != w: continue
            if best is None or r["cost"] < best[1]["cost"]:
                best = ((K, d), r)
    (K, d), r = best
    print(row(f"{h}x{w} lcm (N={math.lcm(h,w)})", L))
    print(row(f"{h}x{w} best K={K} d={d}", r) + f"   lcm/best makespan={L['cost']/r['cost']:.2f}")
print()
print("L4  same work, different group sizes: which uses the least PE-cycles?  GEMM 4096^3, MeshGEMM")
for N in (64, 128, 256, 512, 720):
    r = analytic_circulation_cost(N, N, N, 1, 1, 1, 1, "interleave", "interleave", 4096, 4096, 4096, hw)
    print(row(f"N={N:3d} ({N*N:6d} PEs)", r))
