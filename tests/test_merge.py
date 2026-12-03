import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""v0.3 + v0.4 merge: inside an operator sequence every GEMM may now pick a v0.4 schedule
(circulation on non-square groups, 3D/2.5D layers) via the lgemm_sched kernel."""
import dist_egraph as DE
from dist_egraph import *

def ops_in(term):
    out = []
    def go(t):
        if t[0] not in ("D", "redist"): out.append(t[0])
        for c in t[1:]:
            if isinstance(c, tuple): go(c)
    go(term); return out

print("M1 single GEMM: which kernel wins now, and which v0.4 schedule lgemm_sched chose")
for g in (Group(16, 16), Group(32, 32), Group(16, 64), Group(64, 64)):
    for (m, k, n) in ((512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048)):
        E = EG(*saturate(dgemm(D("A"), D("B"))), {"A": (m, k), "B": (k, n)})
        try:
            cost, term, _, _ = extract(E, g)
            kern = [o for o in ops_in(term) if o.startswith("lgemm")][0]
            ch = DE.SCHED_CHOICE.get((m, k, n, g.h, g.w), "-")
            print(f"   {g.h:2d}x{g.w:<2d} {m:4d}^3: {kern:12s} cost={cost:10.0f}  (lgemm_sched would use: {ch})")
        except RuntimeError as e:
            print(f"   {g.h:2d}x{g.w:<2d} {m:4d}^3: infeasible")
print()
print("M2 TRSM step (X2 = solve(L22, B2 - L21 X1)) and inverse form: kernels per node")
for N, R in ((256, 4096), (512, 512), (1024, 1024)):
    shapes = {"L11": (N, N), "L21": (N, N), "L22": (N, N), "B1": (N, R), "B2": (N, R)}
    X1 = dtrsm(D("L11"), D("B1"))
    X2s = dtrsm(D("L22"), dsub(D("B2"), dgemm(D("L21"), X1)))
    I11 = dinv(D("L11")); I22 = dinv(D("L22"))
    X2i = dadd(dgemm(dneg(dgemm(I22, dgemm(D("L21"), I11))), D("B1")), dgemm(I22, D("B2")))
    Es = EG(*saturate(X2s), shapes); Ei = EG(*saturate(X2i), shapes)
    for g in (Group(32, 32), Group(64, 64), Group(32, 128)):
        try:
            cs, ts, _, _ = extract(Es, g); ci, ti, _, _ = extract(Ei, g)
            ks = [o for o in ops_in(ts) if o.startswith("l")]; ki = [o for o in ops_in(ti) if o.startswith("l")]
            sched = [v for k_, v in DE.SCHED_CHOICE.items() if k_[3:] == (g.h, g.w) and k_[0] in (N,) ]
            print(f"   N={N:4d} R={R:4d} g={g.h}x{g.w}: sub {cs:9.0f} {ks}  inv {ci:9.0f} {ki}  inv/sub={ci/cs:.2f}")
            for key, v in DE.SCHED_CHOICE.items():
                if key[3:] == (g.h, g.w) and key[0] == N and v != "none":
                    print(f"        lgemm_sched for {key[0]}x{key[1]}x{key[2]}: {v}")
        except RuntimeError as e:
            print(f"   N={N:4d} R={R:4d} g={g.h}x{g.w}: infeasible")
