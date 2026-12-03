"""
IR1 for SpMV / SpMM WITHOUT the enumerated search axes (2026-11-27).

sparse.py's search walks five axes I wrote down by hand after reading the baselines: h x w tiling, xp (x pipelining),
split (uniform / nnz block boundaries), tree (chain / binary), reorder (rcm / nnzsnake), and the not-yet-built
stationary (A resident vs X resident, Shah et al.).  The question this file answers: are those axes a SUBSET of the
closure of a few identities, so that a design we did not list is still in the space?

Terms.  blk(A, x, r0, r1, c0, c1) is the product of the sub-matrix A[r0:r1, c0:c1] with x[c0:c1] -- a partial of
y[r0:r1].  Index units are coarse (UNITS_R x UNITS_C tiles of the matrix; a block boundary is a unit boundary).
The root is spmv(A, x) = blk(A, x, 0, R, 0, C).

Identities (the whole algorithm layer -- five, of which I3 is only commutativity):
  I1  column split   blk(.., c0, c1)  =  add( blk(.., c0, m), blk(.., m, c1) )           c0 < m < c1     (any m)
  I2  row split      blk(r0, r1, ..)  =  cat( blk(r0, m, ..), blk(m, r1, ..) )           r0 < m < r1     (any m)
  I3  commutativity  add(p, q) = add(q, p)      (associativity of add / cat and the add-cat interchange
                                                 add(cat(a,b),cat(c,d)) = cat(add(a,c),add(b,d)) are consequences of
                                                 I1 / I2 applied in different orders, so they are not rules)
  I4  permutation    spmv(A, x)  =  unperm( spmv(perm(A, p), permv(x, p)), p )       p in a named set
  I5  transposition  spmv(A, X)  =  T( spmv(T(X), T(A)) )                            -- which operand is stationary

What the enumerated axes become:
  w PE columns, xp segments, split=nnz     all I1 with different cut points (uniform cuts, uniform-then-halved cuts,
                                           nnz-weighted cuts); a 2-level cut (w then xp) is the same e-class as the flat
                                           w*xp cut because I1 ranges compose
  h PE rows, split=nnz on rows             I2
  tree chain / binary                      I3 bracketings of the w (or w*xp) partials
  reorder rcm / nnzsnake                   I4
  stationary A / X                         I5
and the members the axes do NOT contain but the closure does are listed in `beyond_enumeration()`.

Run:  python spmv_egraph.py      (or  python wc.py ir spmv)
"""
from __future__ import annotations
from egglog import *
import time

UNITS_R, UNITS_C = 8, 16        # coarse index units: 8 row units (h = 8 PE rows), 16 column units (w = 8, xp = 2)
PERMS = ("rcm", "nnzsnake")


class M(Expr):
    def __init__(self, name: StringLike) -> None: ...


@function
def spmv(a: M, x: M) -> M: ...
@function
def blk(a: M, x: M, r0: i64, r1: i64, c0: i64, c1: i64) -> M: ...
@function
def add(p: M, q: M) -> M: ...
@function
def cat(p: M, q: M) -> M: ...
@function
def perm(a: M, p: String) -> M: ...
@function
def permv(x: M, p: String) -> M: ...
@function
def unperm(y: M, p: String) -> M: ...
@function
def T(a: M) -> M: ...


def rules(R: int, C: int, N: int):
    a, x, p, q, r, s = vars_("a x p q r s", M)
    r0, r1, c0, c1, m = vars_("r0 r1 c0 c1 m", i64)
    rs = [
        # root -> the full-range partial.  I4 and I5 are applied at the root only (as rewrites of spmv itself they would
        # nest forever: perm(perm(..)), T(T(..))); the inner products are introduced directly as blk terms.
        rewrite(spmv(a, x)).to(blk(a, x, i64(0), i64(R), i64(0), i64(C))),
        # I3 / I4 are NOT separate rules: with blk(..) standing for the sum over its column range and the
        # concatenation over its row range, every contiguous bracketing of adds / cats and the add-cat interchange are
        # already in blk's e-class through I1 / I2 applied in different orders.  Only commutativity is extra.
        rewrite(add(p, q)).to(add(q, p)),
        # I5: the transposed product has X's N columns as its rows and A's C columns as its inner dimension
        rewrite(spmv(a, x)).to(T(blk(T(x), T(a), i64(0), i64(N), i64(0), i64(C)))),
    ]
    for pn in PERMS:                                                                    # I4
        rs.append(rewrite(spmv(a, x)).to(unperm(blk(perm(a, pn), permv(x, pn), i64(0), i64(R), i64(0), i64(C)), pn)))          # I4
        rs.append(rewrite(spmv(a, x)).to(T(unperm(blk(perm(T(x), pn), permv(T(a), pn), i64(0), i64(N), i64(0), i64(C)), pn))))  # I4 o I5
    for mm in range(1, max(R, C, N)):
        rs.append(rule(blk(a, x, r0, r1, c0, c1), c0 < i64(mm), i64(mm) < c1).then(
            union(blk(a, x, r0, r1, c0, c1)).with_(add(blk(a, x, r0, r1, c0, i64(mm)), blk(a, x, r0, r1, i64(mm), c1)))))   # I1
        rs.append(rule(blk(a, x, r0, r1, c0, c1), r0 < i64(mm), i64(mm) < r1).then(
            union(blk(a, x, r0, r1, c0, c1)).with_(cat(blk(a, x, r0, i64(mm), c0, c1), blk(a, x, i64(mm), r1, c0, c1)))))  # I2
    return rs


def saturate(R=UNITS_R, C=UNITS_C, N=1, iters=40, stationary=True, perms=True):
    eg = EGraph()
    for rr in rules(R, C, N):
        eg.register(rr)
    root = eg.let("root", spmv(M("A"), M("x")))
    t0 = time.time()
    for it in range(iters):
        if not eg.run(1).updated: break
    return eg, root, it + 1, time.time() - t0


# ---------------------------------------------------------------- terms of our enumerated designs
def tree_term(parts, tree):
    """bracket a list of partials (left to right = PE column order) the way sparse.spmv_dag does:
    chain = right-to-left accumulation into column 0; binary = stride 1, 2, 4 pairs"""
    if tree == "chain":
        e = parts[-1]
        for t in reversed(parts[:-1]): e = add(t, e)
        return e
    lvl = list(parts)
    while len(lvl) > 1:
        nxt = []
        for j in range(0, len(lvl), 2): nxt.append(add(lvl[j], lvl[j + 1]) if j + 1 < len(lvl) else lvl[j])
        lvl = nxt
    return lvl[0]


def design_term(A, x, rbnd, cbnd, xp=1, tree="chain", reorder=None, stationary="A", N=1):
    """the IR1 term of one point of sparse.py's search: row blocks rbnd, column blocks cbnd, each column block cut
    into xp equal segments (accumulated in segment order, as the schedule does), partials of a row block reduced by
    `tree`, optional permutation, optional operand swap (stationary = X: rows are X's N columns)"""
    if stationary == "X": A, x = T(x), T(A)
    if reorder: A, x = perm(A, reorder), permv(x, reorder)
    rows = []
    for i in range(len(rbnd) - 1):
        parts = []
        for j in range(len(cbnd) - 1):
            segs = [cbnd[j] + (cbnd[j + 1] - cbnd[j]) * s // xp for s in range(xp + 1)]
            e = blk(A, x, i64(rbnd[i]), i64(rbnd[i + 1]), i64(segs[0]), i64(segs[1]))
            for s in range(1, xp): e = add(e, blk(A, x, i64(rbnd[i]), i64(rbnd[i + 1]), i64(segs[s]), i64(segs[s + 1])))
            parts.append(e)
        rows.append(tree_term(parts, tree))
    e = rows[-1]
    for r in reversed(rows[:-1]): e = cat(r, e)
    if reorder: e = unperm(e, reorder)
    if stationary == "X": e = T(e)
    return e


def derivable(eg, root, term) -> bool:
    try:
        eg.check(eq(root).to(term)); return True
    except Exception:
        return False


def uniform(n, k): return [n * i // k for i in range(k + 1)]


def unequal(n, k):
    """k unequal blocks of n units (an nnz-weighted cut of a skewed profile): boundaries at n * (i/k)^1.5, kept strictly increasing"""
    k = min(k, n); b = [0]
    for i in range(1, k): b.append(min(max(round(n * (i / k) ** 1.5), b[-1] + 1), n - (k - i)))
    return b + [n]


def enumerated_designs(R, C, N):
    """every point of the current sparse.py search, in the coarse units: h = R, w = C/2 (xp = 1 or 2), tree, split, reorder, stationary"""
    A, x = M("A"), M("x"); w = C // 2
    d = {}
    for tree in ("chain", "binary"):
        for xp in (1, 2):
            d[f"h={R} w={w} xp={xp} {tree}"] = design_term(A, x, uniform(R, R), uniform(C, w), xp, tree)
    d[f"split=nnz rows {unequal(R, R - 1)} (unequal row blocks)"] = design_term(A, x, unequal(R, R - 1), uniform(C, w), 1, "chain")
    d[f"split=nnz cols {unequal(C, w)} (unequal column blocks)"] = design_term(A, x, uniform(R, R), unequal(C, w), 1, "binary")
    for pn in PERMS: d[f"reorder={pn}, binary"] = design_term(A, x, uniform(R, R), uniform(C, w), 1, "binary", reorder=pn)
    d["reorder=nnzsnake + split=nnz rows + xp=2"] = design_term(A, x, unequal(R, R - 1), uniform(C, w), 2, "chain", reorder="nnzsnake")
    d[f"stationary=X (Shah et al.), N={N} rows, chain"] = design_term(A, x, uniform(N, N), uniform(C, w), 1, "chain", stationary="X", N=N)
    return d


def beyond_enumeration(R, C, N):
    """members of the closure that no axis of sparse.py can express (yet) -- the point of having identities"""
    A, x = M("A"), M("x"); w = C // 2
    d = {}
    # (a) unequal x segments per PE column: PE 0 gets its x in 3 segments, the others in 1
    rows = []
    for i in range(R):
        ps = []
        for j in range(w):
            c0, c1 = 2 * j, 2 * j + 2
            if j == 0: ps.append(add(blk(A, x, i64(i), i64(i + 1), i64(0), i64(1)), blk(A, x, i64(i), i64(i + 1), i64(1), i64(2))))
            else: ps.append(blk(A, x, i64(i), i64(i + 1), i64(c0), i64(c1)))
        rows.append(tree_term(ps, "chain"))
    e = rows[-1]
    for r in reversed(rows[:-1]): e = cat(r, e)
    d["xp differs per PE column (column 0 segmented, others not)"] = e
    # (b) a mixed reduction tree: binary over the left half, chain over the right half, then one add (official "two trains" = two independent reductions)
    rows = []
    for i in range(R):
        ps = [blk(A, x, i64(i), i64(i + 1), i64(2 * j), i64(2 * j + 2)) for j in range(w)]
        rows.append(add(tree_term(ps[:w // 2], "binary"), tree_term(ps[w // 2:], "chain")))
    e = rows[-1]
    for r in reversed(rows[:-1]): e = cat(r, e)
    d["two reduction trains meeting in the middle (binary left, chain right)"] = e
    # (c) column-strip reduction: reduce full-length column strips first, concatenate never (HLRS 1-D layout is the w = 1 case; this is its w-way dual)
    strips = []
    for j in range(w):
        rb = [blk(A, x, i64(i), i64(i + 1), i64(2 * j), i64(2 * j + 2)) for i in range(R)]
        e = rb[-1]
        for r in reversed(rb[:-1]): e = cat(r, e)
        strips.append(e)
    d["reduce whole column strips first (add-cat interchange, a consequence of I1/I2), chain"] = tree_term(strips, "chain")
    # (d) reorder inside the transposed (stationary = X) product
    d["stationary=X with reorder=rcm"] = design_term(A, x, uniform(N, N), uniform(C, w), 1, "binary", reorder="rcm", stationary="X", N=N)
    return d


def negatives(R, C, N):
    A, x = M("A"), M("x"); w = C // 2
    d = {}
    d["a column block dropped (w-1 partials)"] = cat_rows([tree_term([blk(A, x, i64(i), i64(i + 1), i64(2 * j), i64(2 * j + 2)) for j in range(w - 1)], "chain") for i in range(R)])
    d["overlapping column blocks [0,2) + [1,4) + .."] = cat_rows([tree_term([blk(A, x, i64(i), i64(i + 1), i64(0), i64(2)), blk(A, x, i64(i), i64(i + 1), i64(1), i64(4))] +
                                                                          [blk(A, x, i64(i), i64(i + 1), i64(2 * j), i64(2 * j + 2)) for j in range(2, w)], "chain") for i in range(R)])
    d["x permuted but A not"] = unperm(cat_rows([tree_term([blk(perm(A, "rcm"), x, i64(i), i64(i + 1), i64(2 * j), i64(2 * j + 2)) for j in range(w)], "chain") for i in range(R)]), "rcm")
    d["rows concatenated in the wrong order"] = cat_rows([tree_term([blk(A, x, i64(i), i64(i + 1), i64(2 * j), i64(2 * j + 2)) for j in range(w)], "chain") for i in reversed(range(R))])
    return d


def cat_rows(rows):
    e = rows[-1]
    for r in reversed(rows[:-1]): e = cat(r, e)
    return e


if __name__ == "__main__":
    import sys
    R, C, N = UNITS_R, UNITS_C, 2
    if len(sys.argv) > 1: R, C = map(int, sys.argv[1].split("x"))
    eg, root, iters, secs = saturate(R, C, N)
    print(f"saturated spmv(A, x) on {R} x {C} units (N = {N}): {iters} iterations, {secs:.1f} s")
    print("enumerated axes of sparse.py (must all be derivable):")
    for name, t in enumerated_designs(R, C, N).items(): print(f"  [{'ok' if derivable(eg, root, t) else 'NOT DERIVABLE'}] {name}")
    print("members of the closure outside the enumerated axes (derivable = the identities cover designs we never listed):")
    for name, t in beyond_enumeration(R, C, N).items(): print(f"  [{'ok' if derivable(eg, root, t) else 'NOT DERIVABLE'}] {name}")
    print("wrong programs (must be rejected):")
    for name, t in negatives(R, C, N).items(): print(f"  [{'rejected' if not derivable(eg, root, t) else 'BUG: accepted'}] {name}")
