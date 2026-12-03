import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""
Layered triangular kernels on the merged IR.

Two ways to take TRSM and Cholesky off the 2D panel traffic that puts them 12-18x above
the word bound:

 (a) RECURSION: block TRSM / Cholesky are GEMM-shaped except for a shrinking leaf
        solve(L, B) = [solve(L11,B1); solve(L22, B2 - L21 X1)]      -> GEMM gets lgemm_sched (3D / non-square)
        chol(A)    = [chol(A11); A21 L11^{-T}; chol(A22 - L21 L21^T)] -> TRSM recursed, SYRK via gemm_t or transpose+3D
     The leaf (size n/2^d) stays a 2D kernel; its share shrinks geometrically.  This is the
     IR1 rule set applied d times, costed by the merged mapping layer.
 (b) RHS-SPLIT LAYERING for TRSM with r >> n: c = c_r*c_c layers (sub-grids), each layer gets
     a replica of L (its tiles multicast from the 2D layout) and r/c right-hand-side columns,
     and solves independently -- no cross-layer reduce.  Memory c x for L.
Both are compared with the word bounds of lower_bounds.py.
"""
import math
import dist_egraph as DE
import schedule_v4 as S4
import collectives as C
from lower_bounds import bound, W_trsm, W_chol
import explore_chol as X

INF = math.inf


def set_group(g):
    X.G = g


def G():
    return X.G


# ---------------------------------------------------------------- 2D leaf kernels (words, cycles)
# Block-CYCLIC 2D kernels (Elemental's [MC,MR] is element-cyclic): compute is load-balanced,
# the algorithmic block b sets the stage count n/b.  Per stage: the b x b diagonal block is
# gathered and factored/used serially (b^3/3 flops for Cholesky, none for TRSM), the panel is
# broadcast along rows and columns (b*(n/h) + b*(n/w) words per PE), two/three dependent
# stages of latency, and h+w hops of broadcast distance.  Minimised over b.
def trsm_2d(n, r):
    """closed form derived from the dataflow schedule (fit_formulas.py; exact to <0.1%)."""
    import fit_formulas as FF
    g = G(); h, w = g.h, g.w
    c, b = FF.trsm_best(n, r, h, w, g.gamma, g.beta, g.alpha, g.mem)
    if c == INF:
        return INF, INF
    return c, n * n / h + n * n / w + n * r / w


def chol_2d(n):
    """closed form derived from the dataflow schedule (fit_formulas.py; within 7%)."""
    import fit_formulas as FF
    g = G(); h, w = g.h, g.w
    c, b = FF.chol_best(n, h, w, g.gamma, g.beta, g.alpha, g.mem)
    if c == INF:
        return INF, INF
    return c, n * n / h + n * n / w


# ---------------------------------------------------------------- (b) RHS-split layered TRSM
def trsm_rhs_layered(n, r, c_r, c_c, count_replication=True):
    g = G(); h, w = g.h, g.w
    if h % c_r or w % c_c or r % (c_r * c_c):
        return INF, INF, "-"
    c = c_r * c_c
    h_l, w_l = h // c_r, w // c_c
    r_l = r // c
    # memory: L replicated per layer + B/X slice + buffers
    L_pe = n * n / (h_l * w_l)
    B_pe = n * r_l / (h_l * w_l)
    if L_pe + 2 * B_pe > g.mem or n < max(h_l, w_l) or r_l < w_l:
        return INF, INF, "-"
    # solve inside the layer with the 2D kernel on the layer's grid
    gl = DE.Group(h_l, w_l, alpha=g.alpha, beta=g.beta, gamma=g.gamma, mem=g.mem)
    c_solve = DE.kernel_cost("ltrsm_2d", [(n, n), (n, r_l)], gl)
    io = n * n / h_l + n * n / w_l + n * r_l / w_l
    rep_cost, rep_io = 0.0, 0.0
    if count_replication and c > 1:
        # every PE's L tile (n^2/p words) is multicast to the c-1 corresponding PEs of the other
        # layers (blocked layout: spacing h_l / w_l); contention-bound at the receiver
        tile = n * n / (h * w)
        rep_io = (c - 1) * tile
        rep_cost = (c - 1) * tile * g.beta + (c_c * w_l + c_r * h_l) * g.alpha + C.STAGE
    return c_solve + rep_cost, io + rep_io, f"rhs-layered c={c} ({c_r}x{c_c})"


# ---------------------------------------------------------------- (a) recursion
def trsm_rec(n, r, depth, memo={}):
    """best (cost, io, plan) for solve(L, B), L n x n, B n x r, recursing at most `depth` times."""
    key = (n, r, depth, G().h, G().w)
    if key in memo:
        return memo[key]
    cands = []
    c2, io2 = trsm_2d(n, r)
    if c2 < INF:
        cands.append((c2, io2, [f"trsm_2d({n},{r})"]))
    for c_r in (1, 2, 4, 8):
        for c_c in (1, 2, 4, 8):
            if c_r * c_c == 1:
                continue
            cl, iol, name = trsm_rhs_layered(n, r, c_r, c_c)
            if cl < INF:
                cands.append((cl, iol, [f"{name} trsm_2d({n},{r//(c_r*c_c)})"]))
    if depth > 0 and n % 2 == 0:
        h = n // 2
        a = trsm_rec(h, r, depth - 1)
        gc, gio, gname = X.k_gemm(h, h, r)
        if a[0] < INF and gc < INF:
            b = trsm_rec(h, r, depth - 1)
            cands.append((a[0] + gc + b[0], a[1] + gio + b[1],
                          a[2] + [f"gemm({h},{h},{r}) [{gname}]"] + b[2]))
    best = _pick(cands)
    memo[key] = best
    return best


OBJECTIVE = "time"      # or "io": lowest I/O among plans within 5% of the fastest


def _pick(cands):
    if not cands:
        return (INF, INF, ["infeasible"])
    fastest = min(cands, key=lambda t: t[0])
    if OBJECTIVE == "io":
        ok = [c for c in cands if c[0] <= 1.05 * fastest[0]]
        return min(ok, key=lambda t: t[1])
    return fastest


def chol_rec(n, depth, memo={}):
    key = (n, depth, G().h, G().w)
    if key in memo:
        return memo[key]
    cands = []
    c2, io2 = chol_2d(n)
    if c2 < INF:
        cands.append((c2, io2, [f"chol_2d({n})"]))
    if depth > 0 and n % 2 == 0:
        h = n // 2
        a = chol_rec(h, depth - 1)                       # L11
        t = trsm_rec(h, h, depth - 1)                    # L21 = A21 L11^{-T}  (same cost structure as a left TRSM)
        syrk = X.k_syrk(h, h)
        if a[0] < INF and t[0] < INF and syrk:
            sv, (sc, sio, sname) = min(syrk.items(), key=lambda kv: kv[1][0])
            b = chol_rec(h, depth - 1)                   # L22
            cands.append((a[0] + t[0] + sc + b[0], a[1] + t[1] + sio + b[1],
                          a[2] + t[2] + [f"syrk({h}) [{sname}]"] + b[2]))
    best = _pick(cands)
    memo[key] = best
    return best


def summarize(plan):
    from collections import Counter
    c = Counter()
    for p in plan:
        c[p.split("(")[0].split(" [")[0]] += 1
    return dict(c)


if __name__ == "__main__":
    import sys
    OBJECTIVE = sys.argv[1] if len(sys.argv) > 1 else "time"
    print(f"objective = {OBJECTIVE}")
    g_list = [DE.Group(64, 64), DE.Group(128, 128), DE.Group(64, 256)]
    print("TRSM: I/O vs bound as recursion deepens (gamma=1.5, S=12000)\n")
    for (n, r) in ((4096, 4096), (1024, 16384), (4096, 16384)):
        for g in g_list:
            set_group(g); p = g.h * g.w
            lb = bound(W_trsm(n, r), p, g.mem)
            line = []
            for d in (0, 1, 2, 3, 4):
                trsm_rec.__defaults__[0].clear()
                c, io, plan = trsm_rec(n, r, d)
                line.append((d, c, io, plan))
            base = line[0][1]
            if base == INF:
                print(f"  n={n} r={r} {g.h}x{g.w}: infeasible at depth 0"); continue
            print(f"  n={n:5d} r={r:5d} group {g.h:3d}x{g.w:<3d} bound {lb:8.0f} words/PE")
            for d, c, io, plan in line:
                if c == INF: print(f"     depth {d}: infeasible"); continue
                print(f"     depth {d}: makespan {c:10.0f} ({base/c:4.2f}x vs depth0)  I/O {io:9.0f} ({io/lb:5.1f}x bound)  {summarize(plan)}")
        print()
    print("Cholesky: I/O vs bound as recursion deepens\n")
    for n in (4096, 8192):
        for g in g_list:
            set_group(g); p = g.h * g.w
            lb = bound(W_chol(n), p, g.mem)
            line = []
            for d in (0, 1, 2, 3, 4, 5):
                chol_rec.__defaults__[0].clear(); trsm_rec.__defaults__[0].clear()
                c, io, plan = chol_rec(n, d)
                line.append((d, c, io, plan))
            base = next((c for d, c, io, plan in line if c < INF), INF)
            if base == INF:
                print(f"  n={n} {g.h}x{g.w}: infeasible"); continue
            print(f"  n={n:5d} group {g.h:3d}x{g.w:<3d} bound {lb:8.0f} words/PE  (flops/PE {n**3/3/p:.0f})")
            for d, c, io, plan in line:
                if c == INF: print(f"     depth {d}: infeasible"); continue
                util = (n ** 3 / 3) / (p * c / g.gamma)
                print(f"     depth {d}: makespan {c:10.0f} ({base/c:4.2f}x vs shallowest)  util {100*util:5.1f}%  I/O {io:9.0f} ({io/lb:5.1f}x bound)  {summarize(plan)}")
        print()
