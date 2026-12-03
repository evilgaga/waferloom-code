"""
Cholesky A = L L^T in the IR1 e-graph, on top of the TRSM language.

New constructors:
    sblock(a, c, d)   symmetric block matrix [[a, c^T]; [c, d]]  (only the lower part is stored)
    tr(x)             transpose
    chol(a)           the lower Cholesky factor of SPD a
Block rule (R9):
    chol([[A11, A21^T]; [A21, A22]]) = [[L11, 0]; [L21, L22]]  with
        L11 = chol(A11)
        L21 = tr(solve(L11, tr(A21)))              (= A21 L11^{-T}: a TRSM, so R1/R2 apply inside)
        L22 = chol(A22 - L21 * tr(L21))
Transpose algebra (R10): tr(tr(x)) = x, tr(x*y) = tr(y)*tr(x), tr(x+y) = tr(x)+tr(y),
    tr(neg x) = neg tr x, tr(block) and tr(vblock/hblock) layouts, tr(inv(l)) = inv(tr(l)).
Symmetric update (R11): sblock(a,c,d) - block(p,q,r,s)*tr(block(p,q,r,s)) expands blockwise
    so the left-looking variant (update A22's blocks lazily) can be reached.

Variants checked for a 4-block (two-level) matrix:
    V-right  : apply R9 at the top, then R9 inside both diagonal blocks (eager A22 update)
    V-left   : l33 = chol(a8 - (l31 l31^T + l32 l32^T)), l43 = ..., l44 = chol(a10 - ...)
    V-inv    : L21 = A21 * tr(inv(L11)) (inverse-based TRSM inside Cholesky)
    V-mixed  : right-looking Cholesky with the inner TRSM done by substitution (R1)
"""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))

from egglog import *
import trsm_egraph as T

Mat, lblock, block, vblock, solve, inv, neg = T.Mat, T.lblock, T.block, T.vblock, T.solve, T.inv, T.neg


@function
def sblock(a: Mat, c: Mat, d: Mat) -> Mat: ...
@function
def hblock(a: Mat, b: Mat) -> Mat: ...      # [a  b]  (row of blocks) -- the transpose of vblock
@function
def tr(x: Mat) -> Mat: ...
@function
def chol(a: Mat) -> Mat: ...


def chol_rules():
    a, b, c, d, p, q, r, s_, x, y, l = T.vars_("a b c d p q r s x y l", Mat)
    a11, a21, a22 = T.vars_("a11 a21 a22", Mat)
    L11 = chol(a11)
    L21 = tr(solve(L11, tr(a21)))
    return [
        # R9 block Cholesky
        birewrite(chol(sblock(a11, a21, a22))).to(
            lblock(L11, L21, chol(a22 - L21 * tr(L21)))),
        # R10 transpose algebra
        rewrite(tr(tr(x))).to(x),
        birewrite(tr(x * y)).to(tr(y) * tr(x)),
        birewrite(tr(x + y)).to(tr(x) + tr(y)),
        birewrite(tr(neg(x))).to(neg(tr(x))),
        birewrite(tr(inv(l))).to(inv(tr(l))),
        birewrite(tr(block(a, b, c, d))).to(block(tr(a), tr(c), tr(b), tr(d))),
        birewrite(tr(vblock(a, b))).to(hblock(tr(a), tr(b))),
        birewrite(tr(hblock(a, b))).to(vblock(tr(a), tr(b))),
        # block layouts: a 2x2 block is a column of block-rows and a row of block-columns
        birewrite(block(a, b, c, d)).to(vblock(hblock(a, b), hblock(c, d))),
        birewrite(block(a, b, c, d)).to(hblock(vblock(a, c), vblock(b, d))),
        # a TRSM with several right-hand-side block columns is a TRSM per column
        birewrite(solve(l, hblock(x, y))).to(hblock(solve(l, x), solve(l, y))),
        birewrite(inv(l) * hblock(x, y)).to(hblock(inv(l) * x, inv(l) * y)),
        # products of block rows/columns
        rewrite(block(a, b, c, d) * block(p, q, r, s_)).to(
            block(a * p + b * r, a * q + b * s_, c * p + d * r, c * q + d * s_)),
        rewrite(hblock(a, b) * vblock(x, y)).to(a * x + b * y),
        # R11 symmetric update: only the lower part of (A22 - L21 L21^T) is needed
        rewrite(sblock(a, c, d) - block(p, q, r, s_) * tr(block(p, q, r, s_))).to(
            sblock(a - (p * tr(p) + q * tr(q)), c - (r * tr(p) + s_ * tr(q)), d - (r * tr(r) + s_ * tr(s_)))),
        # a 2x2 symmetric block minus a plain symmetric product, blockwise (same shape as R11 but
        # with the product already expanded by the block-product rule)
        rewrite(sblock(a, c, d) - block(p, q, r, s_)).to(sblock(a - p, c - r, d - s_)),
    ]


def extra_algebra():
    """R5/R8 from the TRSM coverage test (vblock distributes; + assoc; neg over +)."""
    a, b, c, d, x, y, z = T.vars_("a b c d x y z", Mat)
    return [
        birewrite(vblock(a, b) - vblock(c, d)).to(vblock(a - c, b - d)),
        birewrite(vblock(a, b) + vblock(c, d)).to(vblock(a + c, b + d)),
        birewrite(neg(vblock(a, b))).to(vblock(neg(a), neg(b))),
        birewrite((x + y) + z).to(x + (y + z)),
        birewrite(neg(x + y)).to(neg(x) + neg(y)),
    ]


def inst_2x2():
    A11, A21, A22 = Mat("A11"), Mat("A21"), Mat("A22")
    root = chol(sblock(A11, A21, A22))
    L11 = chol(A11)
    L21 = tr(solve(L11, tr(A21)))
    L21i = A21 * tr(inv(L11))                 # inverse-based TRSM
    return root, {
        "block Cholesky, inner TRSM as solve": lblock(L11, L21, chol(A22 - L21 * tr(L21))),
        "block Cholesky, inner TRSM by inverse": lblock(L11, L21i, chol(A22 - L21i * tr(L21i))),
        "inverse form written as tr(inv L11) * tr(A21) transposed": lblock(L11, tr(inv(L11) * tr(A21)), chol(A22 - L21 * tr(L21))),
    }


def inst_4block():
    a1, a2, a3 = Mat("a1"), Mat("a2"), Mat("a3")              # A11 = sblock(a1, a2, a3)
    a4, a5, a6, a7 = Mat("a4"), Mat("a5"), Mat("a6"), Mat("a7")  # A21 = block(a4,a5,a6,a7)
    a8, a9, a10 = Mat("a8"), Mat("a9"), Mat("a10")            # A22 = sblock(a8, a9, a10)
    A11 = sblock(a1, a2, a3); A21 = block(a4, a5, a6, a7); A22 = sblock(a8, a9, a10)
    root = chol(sblock(A11, A21, A22))
    # leaf-level factors
    l1 = chol(a1)
    l2 = tr(solve(l1, tr(a2)))
    l3 = chol(a3 - l2 * tr(l2))
    L11 = lblock(l1, l2, l3)
    # right-looking: top-level R9, then expand L21 = tr(solve(L11, tr(A21))) by substitution
    L21 = tr(solve(L11, tr(A21)))
    right = lblock(L11, L21, chol(A22 - L21 * tr(L21)))
    # left-looking (lazy) at the leaf level: L21 = block(l31, l32, l41, l42) with
    #   l31 = a4 l1^{-T}, l32 = (a5 - l31 l2^T) l3^{-T}, l41 = a6 l1^{-T}, l42 = (a7 - l41 l2^T) l3^{-T}
    l31 = tr(solve(l1, tr(a4)))
    l32 = tr(solve(l3, tr(a5 - l31 * tr(l2))))
    l41 = tr(solve(l1, tr(a6)))
    l42 = tr(solve(l3, tr(a7 - l41 * tr(l2))))
    l33 = chol(a8 - (l31 * tr(l31) + l32 * tr(l32)))
    l43 = tr(solve(l33, tr(a9 - (l41 * tr(l31) + l42 * tr(l32)))))
    l44 = chol(a10 - (l41 * tr(l41) + l42 * tr(l42)) - l43 * tr(l43))
    left = lblock(L11, block(l31, l32, l41, l42), lblock(l33, l43, l44))
    # inverse-based: leaf TRSMs by inverse
    l31i = a4 * tr(inv(l1))
    inv_leaf = lblock(L11, block(l31i, l32, l41, l42), lblock(l33, l43, l44))
    return root, {
        "V-right (top-level block rule, L21 as a block TRSM)": right,
        "V-left  (leaf-level, lazy updates of A22)": left,
        "V-inv   (leaf TRSM l31 by explicit inverse)": inv_leaf,
    }


def run(label, root_expr, targets, rules, iters=14):
    eg = EGraph()
    for r in rules:
        eg.register(r)
    root = eg.let("root", root_expr)
    sat = False
    for it in range(1, iters + 1):
        if not eg.run(1).updated:
            sat = True; break
    total = sum(dict(eg.all_function_sizes()).values())
    print(f"{label}: iterations {it}, saturated={sat}, e-nodes={total}")
    cov = 0
    for name, t in targets.items():
        ok = eg.check_bool(eq(root).to(t)); cov += ok
        print(f"   [{'ok' if ok else 'MISSING'}] {name}")
    print(f"   coverage {cov}/{len(targets)}\n")


if __name__ == "__main__":
    rules = T.build_rules() + chol_rules() + extra_algebra()
    run("2x2 block Cholesky", *inst_2x2(), rules)
    run("4-block (two-level) Cholesky", *inst_4block(), rules, iters=20)
