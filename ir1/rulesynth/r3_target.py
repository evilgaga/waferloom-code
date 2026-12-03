"""Targeted synthesis: can enumeration over the sub-grammar {inv, mul, neg, lblock} with leaves {l11,l21,l22}
reach the block-inverse identity R3 (size 11 on the right-hand side)?  Representative-based growth, typed values."""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, "..", ".."))
import sys, numpy as np, numpy.linalg as la, time
sys.path.insert(0, _HERE)
import tri_synth as TS

LEAVES = ["l11", "l21", "l22"]
def fp(e): return TS.fingerprint(e)

def grow(max_size, target_fp):
    by_size = {1: [("leaf", n) for n in LEAVES]}
    seen = {}
    for e in by_size[1]:
        f = fp(e); seen.setdefault(f, []).append(e)
    for s in range(2, max_size + 1):
        t0 = time.time(); out = []
        for a in by_size.get(s - 1, []):
            out += [("neg", a), ("inv", a)]
        for s1 in range(1, s - 1):
            s2 = s - 1 - s1
            for a in by_size.get(s1, []):
                for b in by_size.get(s2, []):
                    out.append(("mul", a, b))
        for s1 in range(1, s - 2):
            for s2 in range(1, s - 1 - s1):
                s3 = s - 1 - s1 - s2
                if s3 < 1: continue
                for a in by_size.get(s1, []):
                    for c in by_size.get(s2, []):
                        for d in by_size.get(s3, []):
                            out.append(("lblock", a, c, d))
        kept = []
        for e in out:
            f = fp(e)
            if f is None: continue
            if f in seen: seen[f].append(e)
            else: seen[f] = [e]; kept.append(e)
        by_size[s] = kept
        hit = [e for e in seen.get(target_fp, []) if e[0] == "lblock"]
        print(f"  size {s}: {len(out)} terms, {len(kept)} new classes, total classes {len(seen)}  [{time.time() - t0:.1f}s]" + (f"  -> R3 FOUND: {TS.show(hit[0])}" if hit else ""))
        if hit: return hit
    return []

if __name__ == "__main__":
    target = ("inv", ("lblock", ("leaf", "l11"), ("leaf", "l21"), ("leaf", "l22")))
    tf = fp(target)
    print("target: inv(lblock(l11, l21, l22)) -- looking for an lblock(...) expression with the same value")
    hits = grow(int(sys.argv[1]) if len(sys.argv) > 1 else 11, tf)
    if hits:
        print("\nsynthesised block-inverse identities (all numerically equal to the target):")
        for h in hits[:5]: print("   inv(lblock(l11,l21,l22)) ==", TS.show(h))
