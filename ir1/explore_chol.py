import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""
Cholesky A = L L^T explored with the merged IR.

Block step on an SPD matrix of order n split in halves:
    L11 = chol(A11)                    diag   : {rep (every PE factors the block redundantly), 2d (h-stage blocked)}
    L21 = A21 L11^{-T}                 trsm   : {sub (right TRSM, 2D blocked), inv (invert L11, then A21 * L11^{-T} as a GEMM)}
    A22 <- A22 - L21 L21^T             syrk   : {gemm_t (per-step reduce, no transpose), tr+3d (transpose L21 on the grid, then best v0.4 GEMM)}
    L22 = chol(A22)                    recurse
All operators run on the whole h x w group one after another (v0.3 convention), so
left- and right-looking orderings have the same serial cost; the search distinguishes
the kernel/schedule choices, which is where WSE-specific trade-offs live.
I/O words per PE are accumulated per kernel and compared with the Cholesky bound.
"""
import math, itertools
import dist_egraph as DE
import schedule_v4 as S4
import collectives as C
from lower_bounds import bound, W_chol

G = None   # current group


def hw():
    return S4.HW(alpha=G.alpha, link=G.beta, gamma=G.gamma, mem=G.mem)


def k_trsm_2d(n, r):
    c = DE.kernel_cost("ltrsm_2d", [(n, n), (n, r)], G)
    mem_ok = (n / G.h) * (n / G.w) + 2 * (n / G.h) * (r / G.w) <= G.mem
    return (c if mem_ok else math.inf), 2 * n * n / max(G.h, G.w) + n * r / G.w


def k_inv(n):
    if n * n <= G.mem // 4:                       # small enough to replicate
        c = DE.kernel_cost("linv_rep", [(n, n)], G); io = n * n     # allgather the block to every PE
        return c, io, "linv_rep"
    c = DE.kernel_cost("linv_pipe", [(n, n)], G); io = 2 * n * n / max(G.h, G.w)
    return c, io, "linv_pipe"


def k_chol_diag(n):
    """returns {variant: (cost, io)}"""
    out = {}
    if n * n <= G.mem // 4:
        # replicated: allgather A11 to every PE (n^2 words) then local factor n^3/3 flops
        out["rep"] = (C.allgather_line(G.w, n * n / (G.h * G.w)) + C.allgather_line(G.h, n * n / G.h)
                      + G.gamma * n ** 3 / 3, n * n)
    # 2D blocked: h stages; per stage broadcast the pivot block along the row and the panel down
    # the column (same structure as ltrsm_2d with r = n), plus local work n^3/(3 h w)
    c = G.gamma * n ** 3 / (3 * G.h * G.w)
    if G.h * G.w > 1:
        per_stage = (C.broadcast_line(G.w, (n / G.h) * (n / G.w)) + C.broadcast_line(G.h, (n / G.h) * (n / G.w)) + C.STAGE)
        c += G.h * per_stage
    out["2d"] = (c, 2 * n * n / max(G.h, G.w))
    return out


def k_gemm(m, k, n):
    c = DE.sched_gemm_cost(m, k, n, G)
    name = DE.SCHED_CHOICE.get((m, k, n, G.h, G.w), "none")
    # I/O: take the circulation/3D family's own accounting
    io = 2 * (k * (m + n) / max(G.h, G.w))     # conservative (2D-like) unless a 3D schedule was chosen
    if name.startswith("3D"):
        parts = name.split()
        cr, cc = parts[2].strip("()").split("x")
        r = S4.analytic_3d_cost(G.h, G.w, int(cr), int(cc), parts[3], m, k, n, hw(), layout=parts[4])
        io = r["comm_words"]
    return c, io, name


def k_syrk(n, k):
    """A22 (n x n) -= L21 (n x k) L21^T"""
    out = {}
    g = S4.analytic_gemm_t_cost(G.h, G.w, n, k, n, hw())
    if g["cost"] < math.inf and g["mem_ok"]:
        out["gemm_t"] = (g["cost"], g["comm_words"], "gemm_t")
    t = C.transpose_grid_rect(G.h, G.w, (n / G.h) * (k / G.w))
    c, io, name = k_gemm(n, k, n)
    if c < math.inf:
        out["tr+3d"] = (t + c, (n / G.h) * (k / G.w) + io, f"transpose + {name}")
    return out


def chol(n, depth):
    """returns best (cost, io, plan) over the variant space at this level, recursing `depth` times."""
    if depth == 0:
        d = k_chol_diag(n)
        v, (c, io) = min(d.items(), key=lambda kv: kv[1][0])
        return c, io, [f"chol({n}) {v}"]
    h = n // 2
    best = None
    diag = k_chol_diag(h)
    syrk = k_syrk(h, h)
    sub_c, sub_io, sub_plan = chol(h, depth - 1)          # L22 after the update (same size h)
    for dv, (dc, dio) in diag.items():
        # L21 = A21 L11^{-T}
        trsm_opts = {}
        c, io = k_trsm_2d(h, h)
        if c < math.inf:
            trsm_opts["sub"] = (c, io, "trsm_2d")
        ic, iio, iname = k_inv(h)
        gc, gio, gname = k_gemm(h, h, h)
        if ic < math.inf and gc < math.inf:
            trsm_opts["inv"] = (ic + gc, iio + gio, f"{iname} + {gname}")
        for tv, (tc, tio, tname) in trsm_opts.items():
            for sv, (sc, sio, sname) in syrk.items():
                total = dc + tc + sc + sub_c          # L11 (depth-1 would recurse too; use diag kernel at this level)
                io = dio + tio + sio + sub_io
                plan = [f"chol({h}) diag:{dv}", f"trsm:{tv} [{tname}]", f"syrk:{sv} [{sname}]"] + sub_plan
                if best is None or total < best[0]:
                    best = (total, io, plan)
    return best


def all_variants(n):
    """enumerate every top-level (diag, trsm, syrk) choice for reporting."""
    h = n // 2
    rows = []
    diag = k_chol_diag(h); syrk = k_syrk(h, h)
    sub_c, sub_io, _ = chol(h, 0)
    c, io = k_trsm_2d(h, h); ic, iio, iname = k_inv(h); gc, gio, gname = k_gemm(h, h, h)
    trsm_opts = {}
    if c < math.inf: trsm_opts["sub"] = (c, io)
    if ic < math.inf and gc < math.inf: trsm_opts["inv"] = (ic + gc, iio + gio)
    for (dv, (dc, dio)), (tv, (tc, tio)), (sv, (sc, sio, _)) in itertools.product(diag.items(), trsm_opts.items(), syrk.items()):
        rows.append((dv, tv, sv, dc + tc + sc + sub_c, dio + tio + sio + sub_io))
    return rows


if __name__ == "__main__":
    print("Cholesky explored on the merged IR (gamma=1.5, S=12000, spatial-model constants)\n")
    for n in (2048, 4096, 8192):
        for g in (DE.Group(32, 32), DE.Group(64, 64), DE.Group(128, 128), DE.Group(32, 128)):
            G = g
            rows = all_variants(n)
            if not rows:
                print(f" n={n:5d} group {g.h}x{g.w}: no feasible variant"); continue
            p = g.h * g.w
            lb = bound(W_chol(n), p, G.mem)
            flops = n ** 3 / 3
            print(f" n={n:5d} group {g.h:3d}x{g.w:<3d}  (Cholesky I/O bound {lb:.0f} words/PE)")
            print(f"    {'diag':5s} {'trsm':5s} {'syrk':7s} {'makespan':>10s} {'util':>6s} {'I/O w/PE':>9s} {'x bound':>7s}")
            for dv, tv, sv, cst, io in sorted(rows, key=lambda r: r[3]):
                util = flops / (p * cst / G.gamma)
                print(f"    {dv:5s} {tv:5s} {sv:7s} {cst:10.0f} {100*util:5.1f}% {io:9.0f} {io/lb:7.1f}")
            best = chol(n, 2)
            print(f"    -> 2-level recursive best: makespan {best[0]:.0f}, I/O {best[1]:.0f} ({best[1]/lb:.1f}x bound); plan: {' | '.join(best[2])}")
        print()
