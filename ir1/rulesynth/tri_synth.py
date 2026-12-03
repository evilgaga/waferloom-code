"""Rule synthesis on the TRIANGULAR grammar (Ruler-style): enumerate expressions over the leaves of a
2x2 lower-triangular block system, fingerprint them numerically, group equal fingerprints into candidate
identities, then ask the existing IR1 e-graph whether each identity is already derivable.  Identities
the current rules cannot derive are the synthesis output (new rule candidates).
Grammar (same operators as trsm_egraph.py): leaves l11 l21 l22 (blocks of L), b1 b2 (right-hand side
blocks), lblock(.,.,.), vblock(.,.), mul, add, sub, neg, inv(lower-triangular), solve(L, B)."""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, "..", ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
import sys, itertools, random, numpy as np
sys.path.insert(0, _ROOT)
import numpy.linalg as la

rng = np.random.default_rng(1)
B = 3                                          # block size for fingerprints
def rand_lower():
    M = np.tril(rng.standard_normal((B, B))); M += B * np.eye(B); return M
def rand():
    return rng.standard_normal((B, B))

# ---- values: scalar blocks are BxB; lblock/vblock produce bigger matrices; keep shapes in a tag
class V:
    def __init__(self, kind, mat): self.kind, self.mat = kind, mat      # kind: 'blk' (BxB), 'L' (2Bx2B lower), 'V' (2BxB)
INSTANCES = 3
LEAVES = ["l11", "l21", "l22", "b1", "b2"]
def leaf_values():
    vals = []
    for _ in range(INSTANCES):
        vals.append({"l11": V("blk", rand_lower()), "l21": V("blk", rand()), "l22": V("blk", rand_lower()), "b1": V("blk", rand()), "b2": V("blk", rand())})
    return vals
INST = leaf_values()

def ev(expr, env):
    """evaluate an expression tree; None if ill-typed or numerically singular"""
    try:
        return _ev(expr, env)
    except (la.LinAlgError, ValueError):
        return None

def _ev(expr, env):
    op = expr[0]
    if op == "leaf": return env[expr[1]]
    args = [_ev(e, env) for e in expr[1:]]
    if any(a is None for a in args): return None
    if op == "neg": return V(args[0].kind, -args[0].mat)
    if op == "inv":
        a = args[0]
        if a.kind == "blk" and expr[1][0] == "leaf" and expr[1][1].startswith("l"): return V("blk", la.inv(a.mat))
        if a.kind == "L": return V("L", la.inv(a.mat))
        if a.kind == "blk": return V("blk", la.inv(a.mat)) if abs(la.det(a.mat)) > 1e-6 else None
        return None
    if op in ("add", "sub"):
        a, b = args
        if a.kind != b.kind or a.mat.shape != b.mat.shape: return None
        return V(a.kind, a.mat + b.mat if op == "add" else a.mat - b.mat)
    if op == "mul":
        a, b = args
        if a.mat.shape[1] != b.mat.shape[0]: return None
        kind = "V" if (a.kind in ("L", "blk") and b.kind == "V") or (a.kind == "L" and b.kind == "V") else ("L" if a.kind == "L" and b.kind == "L" else ("blk" if a.kind == "blk" and b.kind == "blk" else None))
        if kind is None: return None
        return V(kind, a.mat @ b.mat)
    if op == "solve":
        l, b = args
        if l.kind == "blk" and b.kind == "blk" and abs(la.det(l.mat)) > 1e-6: return V("blk", la.solve(l.mat, b.mat))
        if l.kind == "L" and b.kind == "V" and abs(la.det(l.mat)) > 1e-6: return V("V", la.solve(l.mat, b.mat))
        return None
    if op == "lblock":
        a, c, d = args
        if not all(x.kind == "blk" for x in args): return None
        return V("L", np.block([[a.mat, np.zeros((B, B))], [c.mat, d.mat]]))
    if op == "vblock":
        t, b = args
        if not all(x.kind == "blk" for x in args): return None
        return V("V", np.vstack([t.mat, b.mat]))
    return None

def fingerprint(expr):
    vals = []
    for env in INST:
        v = ev(expr, env)
        if v is None: return None
        vals.append((v.kind, np.round(v.mat, 6).tobytes()))
    return tuple(vals)

def size(e): return 1 if e[0] == "leaf" else 1 + sum(size(a) for a in e[1:])

def enumerate_exprs(max_size, reps=False):
    by_size = {1: [("leaf", n) for n in LEAVES]}
    seen = {}
    if reps:
        for e in by_size[1]:
            fp = fingerprint(e)
            if fp is not None: seen.setdefault(fp, []).append(e)
    for s in range(2, max_size + 1):
        out = []
        for a in by_size.get(s - 1, []):
            out += [("neg", a), ("inv", a)]
        for s1 in range(1, s - 1):
            s2 = s - 1 - s1
            for a in by_size.get(s1, []):
                for b in by_size.get(s2, []):
                    out += [("mul", a, b), ("add", a, b), ("sub", a, b), ("solve", a, b), ("vblock", a, b)]
        for s1 in range(1, s - 2):
            for s2 in range(1, s - 1 - s1):
                s3 = s - 1 - s1 - s2
                if s3 < 1: continue
                for a in by_size.get(s1, []):
                    for c in by_size.get(s2, []):
                        for d in by_size.get(s3, []):
                            out.append(("lblock", a, c, d))
        if reps:
            kept = []
            for e in out:
                fp = fingerprint(e)
                if fp is None: continue
                if fp in seen:
                    seen[fp].append(e)               # an identity with the class representative
                else:
                    seen[fp] = [e]; kept.append(e)   # new class: becomes a building block
            out = kept
        by_size[s] = out
    return (by_size, seen) if reps else by_size

def show(e):
    if e[0] == "leaf": return e[1]
    return f"{e[0]}({', '.join(show(a) for a in e[1:])})"

if __name__ == "__main__":
    MAXS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    by_size, classes = enumerate_exprs(MAXS, reps=True)
    total = sum(len(v) for v in by_size.values())
    cands = [(fp, es) for fp, es in classes.items() if len(es) > 1]
    print(f"representative enumeration up to size {MAXS}: {total} class representatives; {len(cands)} classes with >1 expression (candidate identities)")
    # focus: STRUCTURAL identities (mention lblock/vblock/solve/inv together), skipping ring trivia
    def trivial(b, o):
        t = show(b) + show(o)
        return ("lblock" not in t and "vblock" not in t) or "neg(neg(" in t or "inv(inv(" in t
    cands = [(fp, [e for e in es]) for fp, es in cands]
    # ---- derivability under the current IR1 rules (egglog)
    import trsm_egraph as T
    from egglog import EGraph, eq
    def to_eg(e):
        if e[0] == "leaf": return T.Mat(e[1])
        a = [to_eg(x) for x in e[1:]]
        return {"neg": lambda: T.neg(a[0]), "inv": lambda: T.inv(a[0]), "mul": lambda: a[0] * a[1], "add": lambda: a[0] + a[1],
                "sub": lambda: a[0] - a[1], "solve": lambda: T.solve(a[0], a[1]), "lblock": lambda: T.lblock(*a), "vblock": lambda: T.vblock(*a)}[e[0]]()
    rules = T.build_rules()
    derivable, novel = [], []
    for fp, es in cands:
        es = sorted(es, key=size)
        base = es[0]
        for other in es[1:]:
            if trivial(base, other): continue
            eg = EGraph()
            x = eg.let("x", to_eg(base)); y = eg.let("y", to_eg(other))
            eg.register(*rules); eg.run(6)
            try:
                eg.check(eq(x).to(y)); derivable.append((base, other))
            except Exception:
                novel.append((base, other))
    print(f"identities: {len(derivable) + len(novel)} ; derivable by current rules: {len(derivable)} ; NOT derivable (new rule candidates): {len(novel)}")
    # filter trivial novel ones (pure ring identities we deliberately left out: commutativity of +, neg(neg), etc.)
    print("\nexamples derivable (sanity):")
    for b, o in derivable[:4]: print("   ", show(b), " == ", show(o))
    print("\nNOT derivable (sorted by size), first 25:")
    for b, o in sorted(novel, key=lambda t: size(t[0]) + size(t[1]))[:25]: print("   ", show(b), " == ", show(o))
