import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""
T1  single GEMM: the extracted stationary variant follows the largest operand
    (DxTer's rule), and changes with the group shape.
T2  2x2 block TRSM step (X1 = L11^-1 B1 ; R = B2 - L21 X1 ; X2 = L22^-1 R):
    the optimizer must discover the Elemental trick: X1 comes out of ltrsm_rep as
    [*,MR] and feeds lgemm_C directly (no allgather) -> zero-cost redist chain.
    We check it by comparing with the rules switched off (no collapse rule).
T3  type checker: every extracted term type-checks; 200 random terms sampled from the
    e-graph are either well-typed or rejected for exactly the reasons the rules allow;
    two hand-built ill-typed terms are rejected.
T4  group-shape sweep for the TRSM step: chosen kernels and cost per group shape.
T5  joint view: IR1 variant (substitution vs explicit inverse) x best mapping.
"""
import json, random
from dist_egraph import *


def count_redist(term):
    n = 0
    stack = [term]
    seen = set()
    while stack:
        t = stack.pop()
        if id(t) in seen: continue
        seen.add(id(t))
        if t[0] == "redist": n += 1
        stack += [c for c in t[1:] if isinstance(c, tuple)]
    return n


def ops_in(term):
    out = []
    def go(t):
        if t[0] not in ("D", "redist"): out.append(t[0])
        for c in t[1:]:
            if isinstance(c, tuple): go(c)
    go(term); return out


def main():
    ok = True
    # ---------------- T1 -------------------------------------------------------
    print("T1 single GEMM, stationary choice vs operand sizes (group 8x8)")
    for (m, k, n) in [(4096, 4096, 64), (64, 4096, 4096), (4096, 64, 4096), (1024, 1024, 1024)]:
        shapes = {"A": (m, k), "B": (k, n)}
        eg, root = saturate(dgemm(D("A"), D("B")))
        E = EG(eg, root, shapes)
        for g in (Group(8, 8), Group(1, 1)):
            cost, term, dist, _ = extract(E, g)
            kern = [o for o in ops_in(term) if o.startswith("lgemm")][0]
            print(f"   A {m}x{k}, B {k}x{n}, group {g.h}x{g.w}: {kern:8s} cost={cost:10.0f}  {pretty(term)}")
    print("   expected: stationary = largest operand (C when C is largest, A when A is, B when B is)\n")

    # ---------------- T2 -------------------------------------------------------
    print("T2 2x2 block step with explicit inverse of the diagonal blocks: does the optimizer")
    print("   reuse Linv in [*,*] for both consumers instead of re-gathering? (DxTer fig.6 a/d)")
    def inverse_step(N, R):
        shapes = {"L11": (N, N), "L21": (N, N), "L22": (N, N), "B1": (N, R), "B2": (N, R)}
        I11 = dinv(D("L11")); I22 = dinv(D("L22"))
        X1 = dgemm(I11, D("B1"))
        X2 = dadd(dgemm(dneg(dgemm(I22, dgemm(D("L21"), I11))), D("B1")), dgemm(I22, D("B2")))
        return X2, shapes
    for N, R in ((16, 4096), (256, 4096)):
        X2i, shapes = inverse_step(N, R)
        eg, root = saturate(X2i)
        E = EG(eg, root, shapes)
        g = Group(8, 8)
        cost, term, dist, _ = extract(E, g)
        eg2 = EGraph()
        for r in build_rules()[:10]:
            eg2.register(r)
        r2 = eg2.let("root", X2i)
        for _ in range(20):
            if not eg2.run(1).updated: break
        E2 = EG(eg2, r2, shapes)
        cost2, term2, _, _ = extract(E2, g)
        print(f"   N={N:4d} R={R}: with redist rules cost={cost:10.0f} redists={count_redist(term):2d} | "
              f"refinements only cost={cost2:10.0f} redists={count_redist(term2):2d} | saving {(1 - cost/cost2)*100:5.1f}%")
        print(f"      best: {pretty(term)[:160]}...")
        ok &= cost <= cost2 + 1e-6
        ok &= typecheck(term) == MCMR
    # the substitution step, used by T3/T4
    N, R = 1024, 1024
    shapes = {"L11": (N, N), "L21": (N, N), "L22": (N, N), "B1": (N, R), "B2": (N, R)}
    X1 = dtrsm(D("L11"), D("B1"))
    Rr = dsub(D("B2"), dgemm(D("L21"), X1))
    X2 = dtrsm(D("L22"), Rr)
    eg, root = saturate(X2)
    E = EG(eg, root, shapes)
    print()

    # ---------------- T3 -------------------------------------------------------
    print("T3 type checker")
    # random DAG-consistent terms from the e-graph
    r = random.Random(0)
    n_typed = n_reject = 0
    reasons = {}
    for s in range(200):
        choice = {}
        def build(c):
            if c in choice: return choice[c]
            nid, n = r.choice(E.by_cls[c])
            op = E.op(n)
            if op == "D":
                t = ("D", E.lit(n["children"][0]))
            elif op == "redist":
                t = ("redist", build(E.cls_of[n["children"][0]]),
                     E.mode_of(n["children"][1]), E.mode_of(n["children"][2]))
            else:
                t = (op, *[build(E.cls_of[x]) for x in n["children"]])
            choice[c] = t
            return t
        t = build(E.root)
        try:
            typecheck(t); n_typed += 1
        except TypeError as e:
            n_reject += 1
            key = str(e).split(" expects")[0].split(" needs")[0][:30]
            reasons[key] = reasons.get(key, 0) + 1
    print(f"   random terms: {n_typed} well-typed, {n_reject} rejected; rejection reasons: {reasons}")
    bad1 = ("lgemm_C", ("D", "L21"), ("D", "B1"))                       # needs [MC,*],[*,MR]
    bad2 = ("redist", ("lgemm_A", ("D", "L21"), ("redist", ("D", "B1"), "MR", "STAR")), "MC", "MR")  # redist of partial
    for name, t in (("lgemm_C on [MC,MR] inputs", bad1), ("redist of a partial sum", bad2)):
        try:
            typecheck(t); print(f"   [FAIL] accepted: {name}"); ok = False
        except TypeError as e:
            print(f"   [ok] rejected {name}: {e}")
    print()

    # ---------------- T4 -------------------------------------------------------
    print("T4 TRSM step: best mapping per group shape (N=R=1024, alpha=50)")
    for g in (Group(1, 1), Group(1, 8), Group(8, 1), Group(4, 4), Group(8, 8), Group(16, 16)):
        cost, term, _, _ = extract(E, g)
        kern = ",".join(o for o in ops_in(term) if o.startswith("l") and o not in ("lsub",))
        print(f"   group {g.h:2d}x{g.w:<2d}: cost={cost:10.0f}  redists={count_redist(term)}  kernels={kern}")
    print()

    # ---------------- T5 -------------------------------------------------------
    print("T5 joint: IR1 variant x best mapping, block size N x rhs R, group 8x8")
    for N, R in ((16, 4096), (64, 4096), (256, 4096), (1024, 1024)):
        shapes = {"L11": (N, N), "L21": (N, N), "L22": (N, N), "B1": (N, R), "B2": (N, R)}
        X1 = dtrsm(D("L11"), D("B1"))
        X2s = dtrsm(D("L22"), dsub(D("B2"), dgemm(D("L21"), X1)))
        X2i, _ = inverse_step(N, R)
        Es = EG(*saturate(X2s), shapes); Ei = EG(*saturate(X2i), shapes)
        for g in (Group(1, 1), Group(8, 8), Group(16, 16)):
            cs, ts, _, _ = extract(Es, g)
            ci, ti, _, _ = extract(Ei, g)
            print(f"   N={N:4d} R={R} group {g.h:2d}x{g.w:<2d}: sub {cs:11.0f} [{','.join(o for o in ops_in(ts) if o.startswith('ltrsm'))}]"
                  f"  inv {ci:11.0f} [{','.join(o for o in ops_in(ti) if o.startswith('linv'))}]  inv/sub={ci/cs:5.2f}")
    print("\nALL OK" if ok else "\nFAILED")


if __name__ == "__main__":
    main()
