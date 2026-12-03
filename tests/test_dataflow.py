import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""Triangular kernels in dataflow primitives vs the hand formulas."""
import dataflow as DF, schedule_v4 as S4, layered_tri as LT, explore_chol as X, dist_egraph as DE
hw = S4.HW(gamma=1.5)
print("verification + cost of the dataflow TRSM / Cholesky vs the hand formulas (gamma=1.5)")
for (h, w) in ((8, 8), (16, 16), (8, 32)):
    g = DE.Group(h, w, gamma=1.5); X.G = g
    for n in (512, 1024):
        for b in (16, 32, 64):
            if n // b < max(h, w): continue
            S = DF.trsm_2d(h, w, n, n, b); ok, why = S.verify(); r = S.cost(hw)
            f_cost, f_io = LT.trsm_2d(n, n)
            print(f"  TRSM {h:2d}x{w:<2d} n={n:4d} b={b:2d}: verified={ok} dataflow cost={r['cost']:9.0f} (comm {r['comm']:8.0f}, compute {r['compute']:8.0f})"
                  f"  I/O max={r['io_max']:7.0f} mean={r['io_mean']:7.0f} | formula cost={f_cost:9.0f} io={f_io:7.0f}")
            S = DF.chol_2d(h, w, n, b); ok, why = S.verify(); r = S.cost(hw)
            f_cost, f_io = LT.chol_2d(n)
            print(f"  CHOL {h:2d}x{w:<2d} n={n:4d} b={b:2d}: verified={ok} dataflow cost={r['cost']:9.0f} (comm {r['comm']:8.0f}, compute {r['compute']:8.0f})"
                  f"  I/O max={r['io_max']:7.0f} mean={r['io_mean']:7.0f} | formula cost={f_cost:9.0f} io={f_io:7.0f}")
    print()
print("lookahead (L_ji broadcasts issued a stage early):")
for (h, w) in ((8, 8), (16, 16)):
    for b in (16, 32):
        S0 = DF.trsm_2d(h, w, 1024, 1024, b); S1 = DF.trsm_2d(h, w, 1024, 1024, b, lookahead=True)
        print(f"  TRSM {h}x{w} n=1024 b={b}: plain {S0.cost(hw)['cost']:9.0f}  lookahead {S1.cost(hw)['cost']:9.0f}  verified={S1.verify()[0]}")
