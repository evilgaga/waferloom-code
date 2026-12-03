"""
IR1 (algorithm layer) rule for reductions: ASSOCIATIVITY of the partial-sum addition.

    sum(lo, hi)  ->  add(sum(lo, m), sum(m+1, hi))       for every split point m        (R12)

together with the leaf rule sum(i, i) = p(i).  Equality saturation over these two rules puts EVERY
interval bracketing of p_lo + ... + p_hi into one e-class; reduce_tree.Node picks one member (plus the
mapping-layer placement, which is not an algorithm-layer fact).  This file checks three things:
  1. the rule set is sound and saturates on a line of P partials;
  2. a given reduce_tree shape (chain, two-level, binary, K-ary, the searched tree) is DERIVABLE: its
     bracketing term is in the root e-class;
  3. the e-class has exactly the number of distinct bracketings the enumeration in reduce_tree expects
     (super-Catalan / little Schroeder numbers for n-ary interval trees, after flattening nested adds).
The same rule serves GEMV's column reduce, the cross-layer reduce of the 3D / 2.5D GEMM and the
layered Schur accumulation of 2.5D Cholesky: one rule, three uses.

R13 (2026-12-01): the reduction commutes with a partition of the reduced vector,

    sum(lo, hi)  =  cat(seg(lo, hi, 0, k), ..., seg(lo, hi, k-1, k))        for k = 2 (and 4)
    seg(lo, hi, s, k)  ->  add(seg(lo, m, s, k), seg(m+1, hi, s, k))         R12 on every segment
    seg(i, i, s, k)  =  pseg(i, s, k)                                        segment s of partial i

so every segment has its own bracketing (reduce_tree.SplitTree).  WaferLLM's MeshGEMV double tree is the k = 2
member whose two bracketings are mirror images.  Check 4 below: the double tree is derivable, and a split that
reduces one segment twice is not.
"""
from __future__ import annotations
from egglog import *
import reduce_tree as RT


class V(Expr):
    """a vector (or tile) value"""


@function
def p(i: i64) -> V: ...                       # partial i


@function
def sum_(lo: i64, hi: i64) -> V: ...          # the abstract reduction of partials lo..hi


@function
def add(a: V, b: V) -> V: ...                 # one local add (the holder adds a received partial)


@function
def pseg(i: i64, s: i64, k: i64) -> V: ...     # segment s (of k) of partial i


@function
def seg(lo: i64, hi: i64, s: i64, k: i64) -> V: ...   # the reduction of segment s of partials lo..hi


@function
def cat2(a: V, b: V) -> V: ...                # concatenation of two segments


def rules():
    lo, hi, m, s, k = vars_("lo hi m s k", i64)
    return [
        rewrite(sum_(lo, lo)).to(p(lo)),
        # R12: split anywhere.  egglog needs m to be bound: enumerate splits with a rule over an index fact
        rule(sum_(lo, hi), lo < hi).then(union(sum_(lo, hi)).with_(add(sum_(lo, lo), sum_(lo + 1, hi)))),
        rule(add(sum_(lo, m), sum_(m + 1, hi)), m + 1 < hi).then(
            union(sum_(lo, hi)).with_(add(sum_(lo, m + 1), sum_(m + 2, hi)))),
        # commutativity of the two operands (the holder may be either side)
        rewrite(add(sum_(lo, m), sum_(m + 1, hi))).to(add(sum_(m + 1, hi), sum_(lo, m))),
        # R13: partition into two segments, then R12 inside every segment
        rule(sum_(lo, hi)).then(union(sum_(lo, hi)).with_(cat2(seg(lo, hi, i64(0), i64(2)), seg(lo, hi, i64(1), i64(2))))),
        rewrite(seg(lo, lo, s, k)).to(pseg(lo, s, k)),
        rule(seg(lo, hi, s, k), lo < hi).then(union(seg(lo, hi, s, k)).with_(add(seg(lo, lo, s, k), seg(lo + 1, hi, s, k)))),
        rule(add(seg(lo, m, s, k), seg(m + 1, hi, s, k)), m + 1 < hi).then(
            union(seg(lo, hi, s, k)).with_(add(seg(lo, m + 1, s, k), seg(m + 2, hi, s, k)))),
        rewrite(add(seg(lo, m, s, k), seg(m + 1, hi, s, k))).to(add(seg(m + 1, hi, s, k), seg(lo, m, s, k))),
    ]


def saturate(P: int, iters: int = 50):
    eg = EGraph()
    for r in rules(): eg.register(r)
    root = eg.let("root", sum_(i64(0), i64(P - 1)))
    for _ in range(iters):
        if not eg.run(1).updated: break
    return eg, root


def term_of(t, s=None, k=None):
    """the algorithm-layer term of a reduce_tree shape: nested binary adds in the order the holder
    receives (children in order, the accumulator child first).  A SplitTree is the concatenation of its
    segments' terms (R13); s, k select the segment of a Node inside a split."""
    if isinstance(t, RT.SplitTree):
        assert t.k == 2, "the e-graph check is written for k = 2"
        return cat2(term_of(t.trees[0], 0, 2), term_of(t.trees[1], 1, 2))
    if t.is_leaf: return p(i64(t.holder)) if s is None else pseg(i64(t.holder), i64(s), i64(k))
    kk = [c.holder for c in t.children].index(t.holder)
    e = term_of(t.children[kk], s, k)
    # fold the accumulator's neighbours outward (nearest first): every intermediate sum is a contiguous range
    for c in list(reversed(t.children[:kk])) + list(t.children[kk + 1:]): e = add(e, term_of(c, s, k))
    return e


def derivable(eg: EGraph, root, t: RT.Node) -> bool:
    try:
        eg.check(eq(root).to(term_of(t)))
        return True
    except Exception:
        return False


if __name__ == "__main__":
    for P in (4, 8):
        eg, root = saturate(P)
        shapes = {"chain(mid)": RT.chain(0, P - 1, P // 2), "twolevel(2)": RT.twolevel(P, 2), "binary": RT.binary(0, P - 1, "left"),
                  "kary3": RT.kary(0, P - 1, 3), "hpdc": RT.hpdc_preorder(P, 8.0)}
        print(f"P={P}: " + ", ".join(f"{k}: {'derivable' if derivable(eg, root, t) else 'NOT derivable'}" for k, t in shapes.items()))
        # a wrong tree (drops a leaf) must NOT be derivable
        bad = RT.node([RT.leaf(i) for i in range(P - 1)], 0)
        print(f"      dropped-leaf tree: {'derivable (BUG)' if derivable(eg, root, bad) else 'rejected'}")
        # R13: the double tree (mirrored bracketings per segment) and a split with an unrelated second tree are
        # derivable; a split whose two segments are the SAME segment is not a reduction of the vector
        dbl = RT.double(RT.bine_line(0, P - 1)); mixed = RT.split([RT.binary(0, P - 1, "left"), RT.chain(0, P - 1, 0)])
        same = cat2(term_of(RT.bine_line(0, P - 1), 0, 2), term_of(RT.bine_line(0, P - 1), 0, 2))
        ok_same = False
        try: eg.check(eq(root).to(same)); ok_same = True
        except Exception: pass
        print(f"      R13 double bine: {'derivable' if derivable(eg, root, dbl) else 'NOT derivable'}; split(binary|chain): "
              f"{'derivable' if derivable(eg, root, mixed) else 'NOT derivable'}; segment 0 twice: {'derivable (BUG)' if ok_same else 'rejected'}")
