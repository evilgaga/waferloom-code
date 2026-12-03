import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""
After merging SUMMA / Cannon / MeshGEMM into the mapping e-graph (and switching to the
spatial-model constants of Luczynski et al.):

T1  single GEMM: which of the 6 variants is extracted, per shape and group
T2  the e-graph contains every variant (type-checks) -- representation-space check
T3  TRSM 2x2-block step and explicit-inverse step on a 16x16 and 32x32 group
"""
from dist_egraph import *


def ops_in(term):
    out = []
    def go(t):
        if t[0] not in ("D", "redist"): out.append(t[0])
        for c in t[1:]:
            if isinstance(c, tuple): go(c)
    go(term); return out


def count_redist(term):
    n = 0; seen = set(); st = [term]
    while st:
        t = st.pop()
        if id(t) in seen: continue
        seen.add(id(t))
        if t[0] == "redist": n += 1
        st += [c for c in t[1:] if isinstance(c, tuple)]
    return n


def main():
    print("T1 single GEMM: extracted variant (spatial-model constants: 1 cycle/hop, 1 word/cycle, stage 5, gamma 0.5)")
    cases = [(512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048), (4096, 64, 4096), (4096, 4096, 64), (64, 4096, 64)]
    for g in (Group(8, 8), Group(16, 16), Group(32, 32), Group(16, 64)):
        print(f"  group {g.h}x{g.w}")
        for (m, k, n) in cases:
            shapes = {"A": (m, k), "B": (k, n)}
            E = EG(*saturate(dgemm(D("A"), D("B"))), shapes)
            try:
                cost, term, _, _ = extract(E, g)
                kern = [o for o in ops_in(term) if o.startswith("lgemm")][0]
                print(f"     {m:5d}x{k:<5d}x{n:<5d}: {kern:13s} cost={cost:12.3g}  redists={count_redist(term)}")
            except RuntimeError as e:
                print(f"     {m:5d}x{k:<5d}x{n:<5d}: NONE feasible ({e})")
    print()

    print("T2 representation space: every GEMM variant is present and well-typed")
    shapes = {"A": (1024, 1024), "B": (1024, 1024)}
    E = EG(*saturate(dgemm(D("A"), D("B"))), shapes)
    present = {E.op(n) for ns in E.by_cls.values() for _, n in ns}
    for v in ("lgemm_C", "lgemm_A", "lgemm_B", "lgemm_summa", "lgemm_cannon", "lgemm_mesh"):
        print(f"     {v:13s} in e-graph: {v in present}")
    # force-extract each variant with a cost override to show it type-checks
    import dist_egraph as de
    for v in ("lgemm_summa", "lgemm_cannon", "lgemm_mesh"):
        t = (v, ("D", "A"), ("D", "B"))
        print(f"     typecheck {v}: {typecheck(t)}")
    print()

    print("T3 TRSM step: substitution vs explicit inverse, per block size and group")
    for N, R in ((64, 4096), (256, 4096), (512, 512), (1024, 1024)):
        shapes = {"L11": (N, N), "L21": (N, N), "L22": (N, N), "B1": (N, R), "B2": (N, R)}
        X1 = dtrsm(D("L11"), D("B1"))
        X2s = dtrsm(D("L22"), dsub(D("B2"), dgemm(D("L21"), X1)))
        I11 = dinv(D("L11")); I22 = dinv(D("L22"))
        X2i = dadd(dgemm(dneg(dgemm(I22, dgemm(D("L21"), I11))), D("B1")), dgemm(I22, D("B2")))
        Es = EG(*saturate(X2s), shapes); Ei = EG(*saturate(X2i), shapes)
        for g in (Group(16, 16), Group(32, 32), Group(64, 64)):
            try:
                cs, ts, _, _ = extract(Es, g)
                ci, ti, _, _ = extract(Ei, g)
                ks = ",".join(sorted(set(o for o in ops_in(ts) if o.startswith("l"))))
                ki = ",".join(sorted(set(o for o in ops_in(ti) if o.startswith("l"))))
                print(f"     N={N:4d} R={R:4d} g={g.h:2d}x{g.w:<2d}: sub {cs:10.3g} [{ks}]  inv {ci:10.3g} [{ki}]  inv/sub={ci/cs:5.2f}")
            except RuntimeError as e:
                print(f"     N={N:4d} R={R:4d} g={g.h:2d}x{g.w:<2d}: infeasible ({str(e)[:40]})")


if __name__ == "__main__":
    main()
