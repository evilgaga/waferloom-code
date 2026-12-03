import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""Print the extracted mapping on a 4x4 group with a per-node cost breakdown."""
from dist_egraph import *

def breakdown(term, shapes, g):
    rows = []; seen = set()
    def go(t):
        if id(t) in seen: return
        seen.add(id(t))
        op = t[0]
        if op == "D": return
        for c in t[1:]:
            if isinstance(c, tuple): go(c)
        if op == "redist":
            src = typecheck(t[1]); m, n = shape_of(t[1], shapes)
            c = redist_cost(src, (t[2], t[3], ""), m, n, g)
            rows.append((f"redist {pretty(t[1])[:38]:38s} [{src[0]},{src[1]}]→[{t[2]},{t[3]}]", (m, n), c))
        else:
            dims = [shape_of(c, shapes) for c in t[1:] if isinstance(c, tuple)]
            c = kernel_cost(op, dims, g)
            rows.append((f"{op:7s} {', '.join(pretty(x)[:18] for x in t[1:] if isinstance(x, tuple))}", dims[0] if dims else None, c))
    go(term)
    return rows

def show(name, root_expr, shapes, g):
    E = EG(*saturate(root_expr), shapes)
    cost, term, dist, _ = extract(E, g)
    print(f"\n### {name}  on group {g.h}x{g.w}  (alpha={g.alpha}, beta={g.beta}, gamma={g.gamma})")
    print("term:", pretty(term))
    print(f"{'node':75s} {'shape':14s} {'cost':>10s} {'%':>5s}")
    for label, shp, c in breakdown(term, shapes, g):
        print(f"{label:75s} {str(shp):14s} {c:10.0f} {100*c/cost:5.1f}")
    print(f"{'TOTAL':75s} {'':14s} {cost:10.0f}")

for N, R in ((16, 4096), (1024, 1024)):
    shapes = {"L11": (N, N), "L21": (N, N), "L22": (N, N), "B1": (N, R), "B2": (N, R)}
    X1 = dtrsm(D("L11"), D("B1"))
    X2s = dtrsm(D("L22"), dsub(D("B2"), dgemm(D("L21"), X1)))
    I11 = dinv(D("L11")); I22 = dinv(D("L22"))
    X2i = dadd(dgemm(dneg(dgemm(I22, dgemm(D("L21"), I11))), D("B1")), dgemm(I22, D("B2")))
    g = Group(4, 4)
    print(f"\n==================== N={N}, R={R} ====================")
    show("substitution", X2s, shapes, g)
    show("explicit inverse", X2i, shapes, g)
