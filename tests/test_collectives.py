import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT)
"""Validate the reduce models against the claims in Luczynski et al. Fig. 1:
   star optimal at B=1; chain -> optimal for large B; auto-gen <= 1.4x bound; others up to ~6x."""
import math, time
from collectives import *

print("1D reduce: ratio to lower bound (1.0 = optimal).  rows: P, cols: B words")
Bs = [1, 4, 16, 64, 256, 1024, 4096]
for P in (4, 8, 16, 32, 64):
    t0 = time.time()
    lb = {B: lower_bound(P, B) for B in Bs}
    rows = {"star": star, "chain": chain, "tree": tree, "two_phase": two_phase, "auto_gen": auto_gen}
    print(f"  P={P:3d}  (lower bound DP {time.time()-t0:.1f}s)")
    print(f"     {'B':>9s} " + " ".join(f"{B:>7d}" for B in Bs))
    for name, f in rows.items():
        print(f"     {name:>9s} " + " ".join(f"{f(P,B)/lb[B]:7.2f}" for B in Bs))
    worst_auto = max(auto_gen(P, B) / lb[B] for B in Bs)
    print(f"     auto_gen worst ratio {worst_auto:.2f}  (paper: <= 1.4)")
print()
print("single-port check: allgather_line(16, 256) =", allgather_line(16, 256),
      " broadcast_line(16, 256) =", broadcast_line(16, 256))
print("2D reduce 16x16, B=1024: X-Y =", reduce_2d_xy(16, 16, 1024), " snake =", reduce_2d_snake(16, 16, 1024))
print("2D reduce 16x16, B=16:   X-Y =", reduce_2d_xy(16, 16, 16), " snake =", reduce_2d_snake(16, 16, 16))
