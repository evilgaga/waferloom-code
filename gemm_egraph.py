"""
IR1 for GEMM WITHOUT named algorithms (2026-11-23).

Before: dist_egraph.py refined dgemm(a,b) into a hand-written list of leaves (lgemm_summa | lgemm_cannon |
lgemm_mesh | lgemm_sched ...).  The e-graph could only pick from that list.

Now: the algorithm layer has only IDENTITIES, and every known GEMM algorithm is a member it derives:

  R13  k-split        mul(a, b)  =  psum(a, b, c)          c in {2, 4, 8, 16}
                      psum(a, b, c) stands for  sum_{i<c}  mul(kslab(a, i, c), kslab(b, i, c))
  R14  slab nesting   kslab(kslab(a, i, c), j, d)  =  kslab(a, i*d + j, c*d)
  R12  associativity  the partial sum sum(lo, hi) is bracketed any way (reduce_egraph.py), with commutativity
  R15  k-split of a partial: mul(kslab(a,i,c), kslab(b,i,c)) is itself a mul, so R13 applies recursively
                      (a 2-level split  c*d  is the same e-class as a flat split  c*d  by R14)

An algorithm-layer member is therefore (c, bracketing of the c partials).  What used to be the names:
  2D (Cannon / MeshGEMM / SUMMA)  =  c = 1   -- they differ only in the MAPPING of that one member
                                               (placement identity / interleave, broadcast vs shift)
  2.5D with c layers              =  c partials, reduced by some tree
  3D (c = P^(1/3))                =  the same, with the in-layer product done locally
The mapping layer (gemm_mapping.py) takes (c, tree) and adds: layer factorisation c = c_r x c_c, in-layer
family (local / circulation with placement), layout (interleaved / blocked), and the placement of the tree's
holders on the layers.  Cannon, MeshGEMM, SUMMA and the 2x2 row-then-column reduce-scatter are kept as
VERIFICATION TARGETS (they must be derivable), not as rules.
"""
from __future__ import annotations
from egglog import *
import itertools
import reduce_tree as RT


class M(Expr):
    def __init__(self, name: StringLike) -> None: ...


@function
def kslab(a: M, i: i64, c: i64) -> M: ...     # i-th of c slabs along k (columns of A / rows of B)
@function
def mul(a: M, b: M) -> M: ...                 # the full product (all of k)
@function
def psum(a: M, b: M, c: i64) -> M: ...        # sum over c k-slab partials (abstract)
@function
def part(a: M, b: M, lo: i64, hi: i64, c: i64) -> M: ...   # sum of partials lo..hi of a c-way split
@function
def add(x: M, y: M) -> M: ...                 # one local add


SPLITS = (2, 4, 8, 16)


def rules():
    a, b = vars_("a b", M)
    lo, hi, m, i, j, c, d = vars_("lo hi m i j c d", i64)
    rs = []
    for cc in SPLITS:
        rs.append(rewrite(mul(a, b)).to(psum(a, b, i64(cc))))                       # R13
    rs += [
        rewrite(psum(a, b, c)).to(part(a, b, i64(0), c - 1, c)),                   # the abstract sum is a range sum
        rewrite(part(a, b, lo, lo, c)).to(mul(kslab(a, lo, c), kslab(b, lo, c))),   # one partial = a smaller mul (R15)
        # R12 on ranges: split anywhere
        rule(part(a, b, lo, hi, c), lo < hi).then(union(part(a, b, lo, hi, c)).with_(add(part(a, b, lo, lo, c), part(a, b, lo + 1, hi, c)))),
        rule(add(part(a, b, lo, m, c), part(a, b, m + 1, hi, c)), m + 1 < hi).then(
            union(part(a, b, lo, hi, c)).with_(add(part(a, b, lo, m + 1, c), part(a, b, m + 2, hi, c)))),
        rewrite(add(part(a, b, lo, m, c), part(a, b, m + 1, hi, c))).to(add(part(a, b, m + 1, hi, c), part(a, b, lo, m, c))),
        rewrite(kslab(kslab(a, i, c), j, d)).to(kslab(a, i * d + j, c * d)),       # R14
    ]
    return rs


def saturate(iters: int = 12, max_split: int = 4):
    """saturate mul(A, B); splits above max_split are kept out of the e-graph size (R15 makes the space
    infinite otherwise: every partial can be split again)"""
    global SPLITS
    SPLITS = tuple(s for s in (2, 4, 8, 16) if s <= max_split)
    eg = EGraph()
    for r in rules(): eg.register(r)
    root = eg.let("root", mul(M("A"), M("B")))
    for _ in range(iters):
        if not eg.run(1).updated: break
    return eg, root


def term_of(c: int, tree: RT.Node, A=None, B=None):
    """the IR1 term of (c, bracketing): partial i = mul(kslab(A,i,c), kslab(B,i,c)); adds in holder order"""
    A = A or M("A"); B = B or M("B")
    def rec(t: RT.Node):
        if t.is_leaf: return mul(kslab(A, i64(t.holder), i64(c)), kslab(B, i64(t.holder), i64(c)))
        k = [ch.holder for ch in t.children].index(t.holder)
        e = rec(t.children[k])
        # fold the accumulator's neighbours outward (nearest first) so every intermediate is a contiguous range
        for ch in list(reversed(t.children[:k])) + list(t.children[k + 1:]): e = add(e, rec(ch))
        return e
    return rec(tree)


def derivable(eg, root, term) -> bool:
    try:
        eg.check(eq(root).to(term)); return True
    except Exception:
        return False


def members(max_c: int = 8, max_enum: int = 4):
    """the algorithm-layer candidate list: (c, tree) with every interval tree for c <= max_enum and the
    named families above"""
    out = []
    for c in (1, 2, 4, 8, 16):
        if c > max_c: break
        if c == 1: out.append((1, RT.leaf(0))); continue
        if c <= max_enum:
            for t in RT.all_interval_trees(0, c - 1): out.append((c, t))
        else:
            fam = {"chain": RT.chain(0, c - 1, c // 2), "binary": RT.binary(0, c - 1, "mid"), "kary4": RT.kary(0, c - 1, 4), "star": RT.node([RT.leaf(i) for i in range(c)], c // 2)}
            out += [(c, t) for t in fam.values()]
    return out


if __name__ == "__main__":
    eg, root = saturate(max_split=4)
    tests = {
        "2D (Cannon/MeshGEMM/SUMMA share this member)": mul(M("A"), M("B")),
        "2.5D c=2 one add": term_of(2, RT.binary(0, 1)),
        "2.5D c=4 row-then-column pairs (the shipped 3dcirc reduce)": term_of(4, RT.binary(0, 3, "left")),
        "2.5D c=4 chain": term_of(4, RT.chain(0, 3, 0)),
        "2.5D c=4 star at layer 2": term_of(4, RT.node([RT.leaf(i) for i in range(4)], 2)),
        "nested 2x2 split == flat 4": add(add(mul(kslab(kslab(M("A"), i64(0), i64(2)), i64(0), i64(2)), kslab(kslab(M("B"), i64(0), i64(2)), i64(0), i64(2))),
                                              mul(kslab(kslab(M("A"), i64(0), i64(2)), i64(1), i64(2)), kslab(kslab(M("B"), i64(0), i64(2)), i64(1), i64(2)))),
                                          add(mul(kslab(M("A"), i64(2), i64(4)), kslab(M("B"), i64(2), i64(4))), mul(kslab(M("A"), i64(3), i64(4)), kslab(M("B"), i64(3), i64(4))))),
    }
    for name, t in tests.items(): print(f"  [{'ok' if derivable(eg, root, t) else 'NOT DERIVABLE'}] {name}")
    bad = add(mul(kslab(M("A"), i64(0), i64(4)), kslab(M("B"), i64(0), i64(4))), mul(kslab(M("A"), i64(1), i64(4)), kslab(M("B"), i64(1), i64(4))))
    print(f"  [{'rejected' if not derivable(eg, root, bad) else 'BUG: accepted'}] dropped two slabs of a 4-way split")
    wrong = mul(kslab(M("A"), i64(0), i64(2)), kslab(M("B"), i64(1), i64(2)))
    print(f"  [{'rejected' if not derivable(eg, root, wrong) else 'BUG: accepted'}] mismatched slabs A0*B1")
    print("algorithm-layer members (c <= 8):", len(members()))
