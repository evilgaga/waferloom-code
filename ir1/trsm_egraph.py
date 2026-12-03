"""
TRSM (solve L X = B, L lower-triangular) as an equality-saturation problem.

Week-1 deliverable: expression language + rule set, no cost model yet.
Goal: verify that after saturation the e-graph for 2x2 and 4x4 block
systems contains, in the SAME e-class as the root,
  (a) the pure forward-substitution form,
  (b) the pure explicit-inverse form,
  (c) mixed forms (invert some blocks, substitute on others).

Run:  python trsm_egraph.py [--iters N]
"""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))

import argparse
from egglog import *


# ----------------------------------------------------------------------------
# Language
# ----------------------------------------------------------------------------
class Mat(Expr):
    """A matrix expression. Leaves are named blocks."""

    def __init__(self, name: StringLike) -> None: ...
    def __mul__(self, o: Mat) -> Mat: ...
    def __add__(self, o: Mat) -> Mat: ...
    def __sub__(self, o: Mat) -> Mat: ...


@function
def lblock(a: Mat, c: Mat, d: Mat) -> Mat: ...   # lower-triangular [[a 0];[c d]]
@function
def neg(a: Mat) -> Mat: ...
@function
def inv(l: Mat) -> Mat: ...        # L^{-1}
@function
def solve(l: Mat, b: Mat) -> Mat: ...   # L^{-1} B, "as an operation"
@function
def block(a: Mat, b: Mat, c: Mat, d: Mat) -> Mat: ...   # full [[a b];[c d]]
@function
def vblock(t: Mat, b: Mat) -> Mat: ...                   # [t ; b]


# ----------------------------------------------------------------------------
# Rules
# ----------------------------------------------------------------------------
def build_rules():
    l11, l21, l22, l, b, b1, b2 = vars_("l11 l21 l22 l b b1 b2", Mat)
    a, c, d, x, y, z = vars_("a c d x y z", Mat)
    rules = [
        # R1 block forward substitution.
        #   [L11 0; L21 L22] X = [B1; B2]
        #   X1 = L11^{-1} B1,  X2 = L22^{-1} (B2 - L21 X1)
        birewrite(solve(lblock(l11, l21, l22), vblock(b1, b2))).to(
            vblock(solve(l11, b1),
                   solve(l22, b2 - l21 * solve(l11, b1)))),
        # R2 substitution <-> explicit inverse
        birewrite(solve(l, b)).to(inv(l) * b),
        # R3 block inverse of lower-triangular block matrix
        birewrite(inv(lblock(l11, l21, l22))).to(
            lblock(inv(l11),
                   neg(inv(l22) * (l21 * inv(l11))),
                   inv(l22))),
        # R4 block matrix times stacked vector (full and lower-triangular)
        rewrite(block(a, b, c, d) * vblock(x, y)).to(
            vblock(a * x + b * y, c * x + d * y)),
        rewrite(lblock(a, c, d) * vblock(x, y)).to(
            vblock(a * x, c * x + d * y)),
        # R6 negation plumbing
        rewrite(neg(a) * b).to(neg(a * b)),
        birewrite(x - y).to(x + neg(y)),
        # R7 associativity of product (needed so inverted-block forms can
        #    be regrouped into substitution-shaped products)
        birewrite((a * b) * c).to(a * (b * c)),
    ]
    return rules


# ----------------------------------------------------------------------------
# Instances
# ----------------------------------------------------------------------------
def inst_2x2():
    L11, L21, L22 = Mat("L11"), Mat("L21"), Mat("L22")
    B1, B2 = Mat("B1"), Mat("B2")
    L = lblock(L11, L21, L22)
    B = vblock(B1, B2)
    root = solve(L, B)
    targets = {
        "substitution":
            vblock(solve(L11, B1), solve(L22, B2 - L21 * solve(L11, B1))),
        "explicit inverse (undistributed)":
            inv(L) * B,
        "explicit inverse (distributed to leaves)":
            vblock(inv(L11) * B1,
                   neg(inv(L22) * (L21 * inv(L11))) * B1 + inv(L22) * B2),
        "mixed: invert L11, substitute L22":
            vblock(inv(L11) * B1, solve(L22, B2 - L21 * (inv(L11) * B1))),
        "mixed: substitute L11, invert L22":
            vblock(solve(L11, B1), inv(L22) * (B2 - L21 * solve(L11, B1))),
    }
    return root, targets


def inst_4x4():
    # leaves: 4 diagonal triangular blocks l1..l4? no -- a 4x4 block system
    # is a 2x2 block system whose blocks are 2x2 block systems.
    l1, l2, l3 = Mat("l1"), Mat("l2"), Mat("l3")        # L11 = [l1 0; l2 l3]
    l4, l5, l6, l7 = Mat("l4"), Mat("l5"), Mat("l6"), Mat("l7")  # L21 full
    l8, l9, l10 = Mat("l8"), Mat("l9"), Mat("l10")      # L22 = [l8 0; l9 l10]
    b1, b2, b3, b4 = Mat("b1"), Mat("b2"), Mat("b3"), Mat("b4")

    L11 = lblock(l1, l2, l3)
    L21 = block(l4, l5, l6, l7)
    L22 = lblock(l8, l9, l10)
    L = lblock(L11, L21, L22)
    B1 = vblock(b1, b2)
    B2 = vblock(b3, b4)
    B = vblock(B1, B2)
    root = solve(L, B)

    # helper: substitution on a 2x2 block
    def sub2(a, c, d, x1, x2):
        return vblock(solve(a, x1), solve(d, x2 - c * solve(a, x1)))

    # (a) full substitution: substitute at top level AND inside each block
    X1_sub = sub2(l1, l2, l3, b1, b2)
    R = B2 - L21 * X1_sub
    full_sub = vblock(X1_sub, solve(L22, R))  # inner solve(L22, R) can be
                                              # further substituted; checked
                                              # separately below
    # the fully expanded version needs R split into its two rows, which the
    # e-graph does via R4 + R5; we check the intermediate instead and the
    # leaf-level form via "leaf inversion" below.

    # (b) full explicit inverse at top level
    full_inv = inv(L) * B

    # (c) mixed: top-level substitution, every LEAF solve replaced by inverse
    X1_leafinv = vblock(inv(l1) * b1, inv(l3) * (b2 - l2 * (inv(l1) * b1)))
    leaf_inv = vblock(X1_leafinv, solve(L22, B2 - L21 * X1_leafinv))

    # (d) mixed: invert the whole L11 block explicitly, substitute on L22
    invL11 = lblock(inv(l1), neg(inv(l3) * (l2 * inv(l1))), inv(l3))
    blockinv_top = vblock(invL11 * B1, solve(L22, B2 - L21 * (invL11 * B1)))

    targets = {
        "top-level substitution, inner substitution on L11": full_sub,
        "explicit inverse (top level)": full_inv,
        "top-level substitution, leaf-level inverses": leaf_inv,
        "mixed: explicit block inverse of L11, substitute L22": blockinv_top,
    }
    return root, targets


def inst_depth(k: int):
    """2^k x 2^k block TRSM, built recursively. Returns (root, {}) -- no
    hand-written targets; used to measure how the saturated e-graph scales."""
    counter = [0]

    def fresh(p):
        counter[0] += 1
        return Mat(f"{p}{counter[0]}")

    def lower(d):      # lower-triangular block matrix of depth d
        if d == 0:
            return fresh("l")
        return lblock(lower(d - 1), full(d - 1), lower(d - 1))

    def full(d):       # full block matrix of depth d
        if d == 0:
            return fresh("m")
        return block(full(d - 1), full(d - 1), full(d - 1), full(d - 1))

    def rhs(d):
        if d == 0:
            return fresh("b")
        return vblock(rhs(d - 1), rhs(d - 1))

    return solve(lower(k), rhs(k)), {}


# ----------------------------------------------------------------------------
# Counting distinct terms (algorithms) per e-class
# ----------------------------------------------------------------------------
def count_terms(eg: EGraph, root_expr):
    """Number of distinct tree-terms represented by the root e-class.
    Also returns the number of e-classes/e-nodes reachable from the root.
    Cycles (if any) are reported; the count treats them by ignoring back
    edges, i.e. it is a lower bound in that case."""
    import json
    j = json.loads(eg._serialize().to_json())
    nodes = j["nodes"]
    # node id of the root: egglog's serialization has no stable root id, so
    # we find the e-class of the `root` let by extracting and matching ops is
    # fragile; instead find the e-class that contains the top-level solve
    # whose children classes are not referenced by any other node (the
    # unique sink).  Simpler: find all classes, pick the one no node points to.
    cls_of = {nid: n["eclass"] for nid, n in nodes.items()}
    pointed = set()
    for n in nodes.values():
        for c in n["children"]:
            pointed.add(cls_of[c])
    roots = [c for c in set(cls_of.values()) if c not in pointed]
    assert len(roots) == 1, roots
    root_cls = roots[0]
    by_cls = {}
    for nid, n in nodes.items():
        by_cls.setdefault(n["eclass"], []).append(n)
    memo, onstack, cycles = {}, set(), [0]

    def cnt(c):
        if c in memo:
            return memo[c]
        if c in onstack:
            cycles[0] += 1
            return 0
        onstack.add(c)
        total = 0
        for n in by_cls[c]:
            prod = 1
            for ch in n["children"]:
                prod *= cnt(cls_of[ch])
            total += prod
        onstack.discard(c)
        memo[c] = total
        return total

    n_terms = cnt(root_cls)
    return n_terms, len(memo), sum(len(by_cls[c]) for c in memo), cycles[0]


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def run(name, root_expr, targets, iters, show=True):
    print(f"\n=== {name} ===")
    eg = EGraph()
    for r in build_rules():
        eg.register(r)
    root = eg.let("root", root_expr)
    n_iter = 0
    saturated = False
    for n_iter in range(1, iters + 1):
        report = eg.run(1)
        if not report.updated:
            saturated = True
            break
    sizes = dict(eg.all_function_sizes())
    total = sum(sizes.values())
    print(f"iterations run: {n_iter}/{iters}   saturated: {saturated}")
    print("e-nodes (table rows) by constructor: "
          + ", ".join(f"{k}={v}" for k, v in sorted(sizes.items(), key=lambda kv: str(kv[0]))))
    print(f"total e-nodes: {total}")
    print("forms present in root e-class:")
    for label, t in targets.items():
        ok = eg.check_bool(eq(root).to(t))
        print(f"  [{'ok' if ok else 'MISSING'}] {label}")
    n_terms, n_cls, n_nodes, n_cyc = count_terms(eg, root_expr)
    nt = f"{n_terms}" if n_terms < 10**6 else f"~10^{len(str(n_terms)) - 1}"
    print(f"reachable from root: {n_cls} e-classes, {n_nodes} e-nodes; "
          f"distinct tree-terms in root e-class: {nt} "
          f"(tree count: shared subterms may pick different forms "
          f"independently, so this overcounts implementable algorithms; "
          f"the e-node count is the right size measure for exact extraction)"
          + (f"  [cycles seen: {n_cyc}, count is a lower bound]" if n_cyc else ""))
    if show:
        print("a few top-level variants (default size cost):")
        for i, e in enumerate(eg.extract_multiple(root, 4)):
            print(f"  {i}: {e}")
    return eg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--maxdepth", type=int, default=3)
    args = ap.parse_args()
    r2, t2 = inst_2x2()
    run("2x2 block TRSM", r2, t2, args.iters)
    r4, t4 = inst_4x4()
    run("4x4 block TRSM (2-level)", r4, t4, args.iters)
    for k in range(3, args.maxdepth + 1):
        rk, tk = inst_depth(k)
        run(f"{2**k}x{2**k} block TRSM ({k}-level, generic)", rk, tk,
            args.iters, show=False)
