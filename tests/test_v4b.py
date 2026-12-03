import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
import math, time
from schedule_v4 import *
hw = HW()
print("E1c  latency-bound crossover: identity (Cannon) vs interleave (MeshGEMM), GEMM 512^3")
for N in (32, 64, 128):
    row = []
    for pr in ("identity", "interleave"):
        t0 = time.time()
        S = family(N, N, N, 1, 1, 1, pr, pr); ok, _ = S.verify(); c = S.cost(512, 512, 512, hw)
        row.append(f"{pr:10s} maxhop={c['maxhop']:3d} comm={c['comm']:8.0f} total={c['cost']:8.0f} ({time.time()-t0:.0f}s)")
    tile = (512 // N) ** 2
    print(f"   N={N:3d} (tile {tile:3d} words, per-step words {2*tile:3d}): " + " | ".join(row))
print()
print("E3  batching (c shifts per step, a=b=c): 32x32 group")
for (m, k, n) in ((256, 256, 256), (1024, 1024, 1024)):
    print(f"   GEMM {m}x{k}x{n}:")
    for batch in (1, 2, 4, 8):
        S = family(32, 32, 32, batch, batch, batch, "interleave", "interleave")
        ok, why = S.verify(); c = S.cost(m, k, n, hw)
        print(f"      batch={batch}: verified={ok} steps={c['steps']:2d} maxhop={c['maxhop']:2d} "
              f"mem/PE={c['mem']:6.0f} ({'ok' if c['mem_ok'] else 'OVER'})  comm={c['comm']:8.0f} total={c['cost']:8.0f}")
