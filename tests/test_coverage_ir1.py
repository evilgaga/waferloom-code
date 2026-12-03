import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""
IR1 coverage: FLAME-style loop variants of blocked TRSM (L X = B, L lower).
For a 4-block system [l1 0 0 0; l2 l3 0 0; l4 l5 l8 0; l6 l7 l9 l10] X = [b1;b2;b3;b4]:

  V-eager (right-looking, what rule R1 produces):  X1 := solve(L11, B1); B2 := B2 - L21 X1; X2 := solve(L22, B2)
  V-lazy  (left-looking, row by row):              x3 = solve(l8, b3 - (l4 x1 + l5 x2)); x4 = solve(l10, b4 - (l6 x1 + l7 x2) - l9 x3)
  V-lazy' (same, sums grouped differently):        x4 = solve(l10, ((b4 - l6 x1) - l7 x2) - l9 x3)
  V-inv   (explicit inverse of the whole L)        inv(L) B
  V-mixed (invert the diagonal blocks only)        x_i = inv(l_ii) * (b_i - ...)

A variant "is covered" if it lands in the root e-class after saturation.
"""
import sys
from egglog import *
import trsm_egraph as T

Mat, lblock, block, vblock, solve, inv, neg = T.Mat, T.lblock, T.block, T.vblock, T.solve, T.inv, T.neg


def extra_rules():
    a, b, c, d = T.vars_("a b c d", Mat)
    x, y, z = T.vars_("x y z", Mat)
    return [
        # R5: stacking distributes over +, -, neg
        birewrite(vblock(a, b) - vblock(c, d)).to(vblock(a - c, b - d)),
        birewrite(vblock(a, b) + vblock(c, d)).to(vblock(a + c, b + d)),
        birewrite(neg(vblock(a, b))).to(vblock(neg(a), neg(b))),
        # R8: associativity and commutativity of +, neg distributes over +
        birewrite((x + y) + z).to(x + (y + z)),
        birewrite(neg(x + y)).to(neg(x) + neg(y)),
    ]


def variants():
    l1, l2, l3 = Mat("l1"), Mat("l2"), Mat("l3")
    l4, l5, l6, l7 = Mat("l4"), Mat("l5"), Mat("l6"), Mat("l7")
    l8, l9, l10 = Mat("l8"), Mat("l9"), Mat("l10")
    b1, b2, b3, b4 = Mat("b1"), Mat("b2"), Mat("b3"), Mat("b4")
    L11 = lblock(l1, l2, l3); L21 = block(l4, l5, l6, l7); L22 = lblock(l8, l9, l10)
    L = lblock(L11, L21, L22); B1 = vblock(b1, b2); B2 = vblock(b3, b4); B = vblock(B1, B2)
    root = solve(L, B)
    x1 = solve(l1, b1)
    x2 = solve(l3, b2 - l2 * x1)
    X1 = vblock(x1, x2)
    eager = vblock(X1, solve(L22, B2 - L21 * X1))
    x3 = solve(l8, b3 - (l4 * x1 + l5 * x2))
    x4 = solve(l10, b4 - (l6 * x1 + l7 * x2) - l9 * x3)
    lazy = vblock(X1, vblock(x3, x4))
    x4b = solve(l10, ((b4 - l6 * x1) - l7 * x2) - l9 * x3)
    lazy_b = vblock(X1, vblock(x3, x4b))
    x4c = solve(l10, b4 - ((l6 * x1 + l7 * x2) + l9 * x3))
    lazy_c = vblock(X1, vblock(x3, x4c))
    full_inv = inv(L) * B
    m1 = inv(l1) * b1
    m2 = inv(l3) * (b2 - l2 * m1)
    m3 = inv(l8) * (b3 - (l4 * m1 + l5 * m2))
    m4 = inv(l10) * (b4 - (l6 * m1 + l7 * m2) - l9 * m3)
    mixed = vblock(vblock(m1, m2), vblock(m3, m4))
    return root, {
        "V-eager  (right-looking, 2-block)": eager,
        "V-lazy   (left-looking, row by row)": lazy,
        "V-lazy'  (left-looking, sums grouped left)": lazy_b,
        "V-lazy'' (left-looking, sums grouped right)": lazy_c,
        "V-inv    (explicit inverse of L)": full_inv,
        "V-mixed  (diagonal blocks inverted, lazy rows)": mixed,
    }


def run(rules, label, iters=12):
    eg = EGraph()
    for r in rules:
        eg.register(r)
    root_expr, targets = variants()
    root = eg.let("root", root_expr)
    sat = False
    for it in range(1, iters + 1):
        if not eg.run(1).updated:
            sat = True; break
    total = sum(dict(eg.all_function_sizes()).values())
    print(f"{label}: iterations {it}, saturated={sat}, e-nodes={total}")
    cov = 0
    for name, t in targets.items():
        ok = eg.check_bool(eq(root).to(t))
        cov += ok
        print(f"   [{'ok' if ok else 'MISSING'}] {name}")
    print(f"   coverage {cov}/{len(targets)}\n")


if __name__ == "__main__":
    run(T.build_rules(), "original rule set (R1-R4, R6, R7)")
    run(T.build_rules() + extra_rules(), "with R5 (vblock distributes over +/-/neg) and R8 (+ assoc, neg over +)", iters=16)
