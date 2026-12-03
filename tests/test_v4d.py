import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
"""Validate the analytic costs against the explicit evaluator, then search large groups."""
import math, time
from schedule_v4 import *
hw = HW()

print("V0 validity condition K/batch >= max(h,w): explicit verifier on non-square + batch>1 cases")
for (h, w, K, batch) in ((12, 18, 18, 1), (12, 18, 36, 2), (12, 18, 24, 2), (12, 18, 12, 1), (8, 24, 48, 2), (8, 24, 16, 2)):
    S = family(h, w, K, batch, batch, batch, "interleave", "interleave")
    ok, why = S.verify()
    print(f"   {h}x{w} K={K} batch={batch}: predicted_valid={family_valid(h, w, K, batch)} verifier={ok} {'' if ok else why}")
print()
print("V  analytic vs explicit (must match)")
cases = [(8, 8, 8, 1, "identity", "identity", 256, 256, 256),
         (8, 8, 8, 1, "interleave", "interleave", 256, 256, 256),
         (8, 8, 16, 2, "interleave", "interleave", 256, 256, 256),
         (12, 18, 18, 1, "identity", "identity", 512, 512, 512),
         (24, 36, 36, 1, "interleave", "interleave", 512, 512, 512),
         (32, 32, 32, 1, "interleave", "interleave", 512, 512, 512)]
for (h, w, K, batch, pr, pc, m, k, n) in cases:
    S = family(h, w, K, batch, batch, batch, pr, pc)
    ok, _ = S.verify(); ex = S.cost(m, k, n, hw); an = analytic_family_cost(h, w, K, batch, pr, pc, m, k, n, hw)
    print(f"   {h:2d}x{w:<2d} K={K:2d} batch={batch} {pr[:3]}/{pc[:3]}: verified={ok} explicit={ex['cost']:10.1f} analytic={an['cost']:10.1f} "
          f"{'MATCH' if abs(ex['cost']-an['cost']) < 1e-6*max(1,ex['cost']) else 'DIFF'}  (mem {ex['mem']:.0f}/{an['mem']:.0f}, hop {ex['maxhop']}/{an['maxhop']})")
for c in (1, 2, 4):
    S = replicated_family(32, 32, 32, c, "interleave")
    ok, _ = S.verify(); ex = S.cost(256, 256, 256, hw); an = analytic_replicated_cost(32, 32, 32, c, "interleave", 256, 256, 256, hw)
    print(f"   replicated c={c} 32x32: verified={ok} explicit={ex['cost']:10.1f} analytic={an['cost']:10.1f} "
          f"{'MATCH' if abs(ex['cost']-an['cost']) < 1e-6*max(1,ex['cost']) else 'DIFF'}")
print()

print("L1 square groups, GEMM 4096^3 and 16384^3: Cannon (identity) vs MeshGEMM (interleave), fp32")
for (m, k, n) in ((4096, 4096, 4096), (16384, 16384, 16384)):
    print(f"   {m}^3:")
    for N in (128, 256, 512, 720):
        rows = []
        for pl in ("identity", "interleave"):
            r = analytic_family_cost(N, N, N, 1, pl, pl, m, k, n, hw)
            rows.append(f"{pl[:5]} comm={r['comm']:10.0f} total={r['cost']:10.0f} mem={r['mem']:6.0f}{'' if r['mem_ok'] else '!'}")
        ri = analytic_family_cost(N, N, N, 1, "identity", "identity", m, k, n, hw)
        rm = analytic_family_cost(N, N, N, 1, "interleave", "interleave", m, k, n, hw)
        print(f"      N={N:3d} tile={(m//N)**2 if m % N == 0 else m*m/(N*N):8.1f}w | " + " | ".join(rows) + f" | mesh/cannon={rm['cost']/ri['cost']:.2f}")
print()

print("L2 non-square groups (WaferLLM-like core counts), GEMM 4096^3: lcm scheme vs K=w family")
for (h, w) in ((480, 720), (512, 720), (600, 720), (540, 720), (660, 720), (16, 64)):
    L = analytic_lcm_cost(h, w, 4096, 4096, 4096, hw)
    best = None
    for batch in (1, 2, 4, 8):
        for K in sorted({w * batch, h * batch, max(h, w) * batch, 2 * max(h, w) * batch}):
            if not family_valid(h, w, K, batch): continue
            for pl in ("interleave",):
                S = family(h, w, K, batch, batch, batch, pl, pl)
                # verify on a scaled-down proxy with the same divisibility structure is unsafe;
                # verify directly (fast: the family tables are O(h*w*steps) sets) only when small
                r = analytic_family_cost(h, w, K, batch, pl, pl, 4096, 4096, 4096, hw)
                if r["mem_ok"] and (best is None or r["cost"] < best[0]):
                    best = (r["cost"], K, batch, r)
    if best is None:
        print(f"   {h:3d}x{w:<3d}: no valid family member fits memory"); continue
    cb, K, batch, r = best
    print(f"   {h:3d}x{w:<3d}: lcm N={math.lcm(h,w):5d} steps={L['steps']:5d} cost={L['cost']:10.0f} mem={L['mem']:5.0f} | "
          f"best K={K:4d} batch={batch} steps={r['steps']:4d} cost={cb:10.0f} mem={r['mem']:5.0f}  lcm/best={L['cost']/cb:5.2f}")
print("   (validity condition K/batch >= max(h,w) checked by the explicit verifier in V0)")
print()

print("L3 replication in the latency-bound regime: 512x512 group, GEMM 4096^3 (8x8-word tiles)")
for c in (1, 2, 4, 8):
    r = analytic_replicated_cost(512, 512, 512, c, "interleave", 4096, 4096, 4096, hw)
    print(f"   c={c}: steps={r['steps']:3d} comm={r['comm']:9.0f} compute={r['compute']:9.0f} total={r['cost']:9.0f} mem={r['mem']:6.0f} {'ok' if r['mem_ok'] else 'OVER'}")
