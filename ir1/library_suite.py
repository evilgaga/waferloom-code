import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""
Library-class coverage: BLAS3 (SYRK, TRMM, SYMM) + factorizations (LU, QR) + a solve chain +
the shape axis, all costed on the merged IR with the WSE resource module (gamma=1.5).

New kernels are built only from existing primitives:
  SYRK  C = A A^T        : the per-step-reduce GEMM-T schedule computing only the lower
                           blocks (ceil((h+1)/2) of the h steps), W = n^2 k / 2
  TRMM  B = L B          : the 3D/circulation GEMM with the zero blocks of L skipped
                           (block-cyclic rows so the triangular load balances), W = n^2 r / 2
  SYMM  C = S B          : GEMM where the upper blocks of S are read as transposes of the
                           lower ones: one grid transpose of half of S + the 3D GEMM, W = n^2 r
  LU    (tournament piv.): per panel: local LU of the (t x B) panel slice on every PE row,
                           tournament = reduce tree over h rows with b x b payloads (collectives),
                           row swaps as a small permutation redist, row-panel TRSM, then the
                           trailing GEMM update; 2D or 2.5D with layered Schur accumulation
                           (as chol_25d, non-symmetric: two panels), W = n^3 / 3
  QR    (CAQR / TSQR)    : per panel: TSQR = local QR per PE row + reduction tree of R
                           factors (collectives tree with b x b payload and a 2b x b QR per
                           merge), apply Q^T to the trailing matrix (broadcast down the tree),
                           W ~ 2 n^3 / 3 multiplications (Householder: (4/3) n^3 flops)
  SPD solve chain        : Cholesky (2.5D, c layers) -> L X = B -> L^T Y = X, costing the
                           layout handoff (2.5D's replicated L is exactly what the RHS-split
                           TRSM wants; a 2D Cholesky must replicate L first)
"""
import math
import dist_egraph as DE
import schedule_v4 as S4
import collectives as C
import layered_tri as LT
import explore_chol as X
import chol_25d as C25
from lower_bounds import bound

INF = math.inf
GAMMA = 1.5


def hw_of(g):
    return S4.HW(alpha=g.alpha, link=g.beta, gamma=g.gamma, mem=g.mem)


def eff(cost, flops, g):
    return flops / (g.h * g.w * cost / g.gamma) if cost < INF else 0.0


# ----------------------------------------------------------------------------- BLAS3
def syrk_cost(n, k, g):
    """C (n x n, lower) = A (n x k) A^T.  GEMM-T schedule, only the lower blocks."""
    h, w = g.h, g.w
    r = S4.analytic_gemm_t_cost(h, w, n, k, n, hw_of(g))
    if r["cost"] == INF:
        return INF, INF
    steps_full = h
    steps = math.ceil((h + 1) / 2)
    frac = steps / steps_full
    cost = r["compute"] * frac + r["comm"] * frac
    io = r["comm_words"] * frac
    return cost, io


def trmm_cost(n, r, g):
    """B (n x r) = L (n x n, lower) B: GEMM with the zero blocks skipped (block-cyclic L rows)."""
    c = DE.sched_gemm_cost(n, n, r, g)
    name = DE.SCHED_CHOICE.get((n, n, r, g.h, g.w), "none")
    if c == INF:
        return INF, INF, name
    # half the k-blocks per row on average; +1/h imbalance for the diagonal block row
    return c * (0.5 + 1.0 / g.h), 0.5 * n * (n + r) / max(g.h, g.w), name


def symm_cost(n, r, g):
    """C = S B, S symmetric stored lower: transpose half of S on the grid, then the 3D GEMM."""
    c = DE.sched_gemm_cost(n, n, r, g)
    name = DE.SCHED_CHOICE.get((n, n, r, g.h, g.w), "none")
    if c == INF:
        return INF, INF, name
    tile = (n / g.h) * (n / g.w)
    t = C.transpose_grid_rect(g.h, g.w, tile / 2)
    return c + t, n * (n + r) / max(g.h, g.w) + tile / 2, name


# ----------------------------------------------------------------------------- LU (tournament pivoting)
def lu_cost(n, g, c_r=1, c_c=1, B=128, layout="interleaved"):
    """2D (c=1) or 2.5D layered LU with tournament pivoting."""
    h, w = g.h, g.w
    if h % c_r or w % c_c or n % B:
        return {"cost": INF}
    c = c_r * c_c
    h_l, w_l = h // c_r, w // c_c
    p, p_l = h * w, h_l * w_l
    gam, lk, a = g.gamma, g.beta, g.alpha
    mem = n * n / p_l + 2 * n * B / p_l + 2 * B * B
    if mem > g.mem:
        return {"cost": INF}
    if layout == "interleaved":
        inlayer_colors, cross_colors, stretch, spacing, phases = 2 * (c_r + c_c), 3, max(c_r, c_c), 1, 1
    else:
        inlayer_colors = 4
        avail = S4.COLOR_BUDGET - S4.COLOR_RESERVE - inlayer_colors
        conc = max(1, avail // S4.CHAIN_COLORS)
        cross_colors, stretch, spacing = S4.CHAIN_COLORS * min(conc, max(h_l, w_l)), 1, max(h_l, w_l)
        phases = math.ceil(max(h_l, w_l) / conc) if c > 1 else 1
    colors = inlayer_colors + (cross_colors if c > 1 else 0)
    total = io = panel_t = 0.0
    for k in range(n // B):
        t = n - k * B
        # --- panel (one layer): local LU of the t x B column panel, rows cyclic over h_l PE rows
        local_rows = t / h_l
        panel = gam * (2 * local_rows * B * B)                         # local partial LU
        # tournament: reduce tree over h_l PE rows, payload b x b candidates, a 2B x B LU per merge
        panel += C.reduce_line(h_l, B * B) + math.log2(max(2, h_l)) * gam * (2 * B ** 3)     # merge of two B x B candidate sets (structured)
        panel += a * (h_l + w_l) + C.STAGE                             # apply pivots (row swaps)
        # row panel: U12 = L11^{-1} A12 : TRSM with t-B right-hand sides (cyclic over w_l columns)
        panel += gam * (B * B * (t - B)) / w_l + C.broadcast_line(w_l, B * B) + C.STAGE
        panel_t += panel
        io += (t * B / p_l + B * B + (t - B) * B / p_l) / c
        if c > 1:
            words = 2 * t * B / p_l                                      # both panels to other layers
            total += (words * lk + spacing * (c_r + c_c) * a + C.STAGE) * phases
            io += words
        # --- trailing update (in-layer, rank B/c): A22 -= L21 U12
        if t - B > 0:
            slab = B / c
            comp = gam * 2 * (t - B) * (t - B) * slab / p_l
            bw = ((t - B) / h_l) * slab + ((t - B) / w_l) * slab
            total += comp + bw * lk + (h_l + w_l) * stretch * a + 2 * C.STAGE
            io += bw
        if c > 1 and t - B > 0:
            words = 2 * (t - B) * B / p_l
            total += (C.reduce_line(c, words) + spacing * (c_r + c_c) * a) * phases
            io += words * (1 - 1 / c)
    total += panel_t
    lb = bound(n ** 3 / 3, p, g.mem)
    return {"cost": total, "io": io, "bound": lb, "ratio": io / lb, "panel": panel_t,
            "colors": colors, "colors_ok": colors <= S4.COLOR_BUDGET - S4.COLOR_RESERVE,
            "util": eff(total, 2 * n ** 3 / 3, g), "mem": mem, "c": c, "B": B, "layout": layout}


def lu_search(n, g):
    best = None
    for c_r in (1, 2, 4):
        for c_c in (1, 2, 4):
            for B in (8, 16, 32, 64, 128):
                for layout in (("interleaved", "blocked") if c_r * c_c > 1 else ("blocked",)):
                    r = lu_cost(n, g, c_r, c_c, B, layout)
                    if r["cost"] < INF and r["colors_ok"] and (best is None or r["cost"] < best["cost"]):
                        best = r
    return best


# ----------------------------------------------------------------------------- QR (CAQR with TSQR panels)
def caqr_cost(n, g, B=128):
    """2D CAQR: n/B panels; TSQR per panel (tree over h PE rows), then apply Q^T to the trailing
    matrix (Householder vectors broadcast along rows, trailing update balanced)."""
    h, w, p = g.h, g.w, g.h * g.w
    gam, lk, a = g.gamma, g.beta, g.alpha
    if n % B or 2 * n * n / p > g.mem:
        return {"cost": INF}
    total = io = tree_t = 0.0
    for k in range(n // B):
        t = n - k * B
        local_rows = t / h
        local_qr = gam * (2 * local_rows * B * B)                       # local Householder QR of the slice
        # TSQR reduction tree over the h PE rows: payload R (B x B), a QR of a 2B x B stack per merge
        tree = C.reduce_line(h, B * B / 2) + math.log2(max(2, h)) * gam * (2 * B ** 3)    # QR of two stacked triangles per merge
        # apply Q^T to the trailing t x (t - B): broadcast the Householder vectors of the panel
        # along the row (t*B/h words per PE), balanced update 4 (t)(t-B) B / p flops
        bcast = C.broadcast_line(w, t * B / (h * w)) + C.STAGE
        upd = gam * 4 * t * (t - B) * B / p if t - B > 0 else 0.0
        # the tree's merge factors must also be applied down the tree: broadcast of B x B blocks
        tree_apply = C.broadcast_line(h, B * B) + math.log2(max(2, h)) * C.STAGE
        total += local_qr + tree + tree_apply + bcast + upd
        tree_t += tree + tree_apply
        io += t * B / (h * w) + B * B + (t * B / h) / w * (w - 1) / w + (t - B) * B / (h * w)
    lb = bound(2 * n ** 3 / 3, p, g.mem)
    return {"cost": total, "io": io, "bound": lb, "ratio": io / lb, "tree": tree_t,
            "util": eff(total, 4 * n ** 3 / 3, g), "B": B}


def caqr_search(n, g):
    best = None
    for B in (8, 16, 32, 64, 128):
        r = caqr_cost(n, g, B)
        if r["cost"] < INF and (best is None or r["cost"] < best["cost"]):
            best = r
    return best


# ----------------------------------------------------------------------------- SPD solve chain
def spd_solve_chain(n, r, g):
    """A X = B with A SPD: chol -> L Y = B -> L^T X = Y.  Two plans: 2.5D Cholesky (c layers,
    L replicated per layer) handing L to an RHS-split TRSM with the same c (no transition),
    vs 2D Cholesky + 2D TRSM, vs 2D Cholesky + layered TRSM (pays the replication)."""
    out = {}
    fastest, lowio, rows = C25.search(g.h, g.w, n, g)
    if fastest is None:
        return out
    two_d = [x for x in rows if x[0][0] * x[0][1] == 1]
    X.G = g
    LT.OBJECTIVE = "time"
    LT.trsm_rec.__defaults__[0].clear()
    t2d_c, t2d_io, _ = LT.trsm_rec(n, r, 0) if LT.trsm_2d(n, r)[0] < INF else (INF, INF, None)
    if two_d:
        cfg, rr = min(two_d, key=lambda x: x[1]["cost"])
        out["2D chol + 2D trsm x2"] = (rr["cost"] + 2 * t2d_c, rr["io"] + 2 * t2d_io)
    cfg, rr = fastest
    c_r, c_c = cfg[0], cfg[1]
    if c_r * c_c > 1:
        tl_c, tl_io, name = LT.trsm_rhs_layered(n, r, c_r, c_c, count_replication=False)   # L already replicated
        if tl_c < INF:
            out[f"2.5D chol c={c_r*c_c} + layered trsm x2 (handoff free)"] = (rr["cost"] + 2 * tl_c, rr["io"] + 2 * tl_io)
        if two_d:
            cfg2, r2 = min(two_d, key=lambda x: x[1]["cost"])
            tl_c2, tl_io2, _ = LT.trsm_rhs_layered(n, r, c_r, c_c, count_replication=True)
            if tl_c2 < INF:
                out[f"2D chol + layered trsm x2 (pays replication)"] = (r2["cost"] + 2 * tl_c2, r2["io"] + 2 * tl_io2)
    return out


# ----------------------------------------------------------------------------- shape axis
def shape_axis(g):
    rows = []
    hw = hw_of(g)
    # tall-skinny GEMM: (65536 x 256) * (256 x 256) on the full group
    m, k, n = 65536, 256, 256
    c = DE.sched_gemm_cost(m, k, n, g); name = DE.SCHED_CHOICE.get((m, k, n, g.h, g.w), "none")
    rows.append(("tall-skinny GEMM 65536x256x256", c, eff(c, 2 * m * k * n, g), name))
    # batched small: 1024 independent 256^3 GEMMs, each on a 16x16 sub-group of a 512x512 mesh
    gs = DE.Group(16, 16, gamma=g.gamma)
    c = DE.sched_gemm_cost(256, 256, 256, gs); name = DE.SCHED_CHOICE.get((256, 256, 256, 16, 16), "none")
    rows.append(("batched 1024 x (256^3) on 16x16 groups", c, eff(c, 2 * 256 ** 3, gs), name))
    # TSQR of a 65536 x 128 panel: just the panel step of CAQR
    r = min((caqr_cost(128, DE.Group(512, 1, gamma=g.gamma), B=b) for b in (8, 16, 32, 64, 128)), key=lambda x: x['cost'])
    rows.append(("TSQR panel 65536x128 (512 PE rows)", r["cost"] if r["cost"] < INF else INF, 0.0, "tree over 512 rows"))
    return rows


if __name__ == "__main__":
    print("Library-class suite on the WSE module (gamma=1.5, S=12000, 24 colors)\n")
    groups = [DE.Group(128, 128, gamma=GAMMA), DE.Group(64, 256, gamma=GAMMA)]
    print("BLAS3")
    for g in groups:
        n, k, r = 4096, 4096, 4096
        sc, sio = syrk_cost(n, k, g)
        tc, tio, tname = trmm_cost(n, r, g)
        mc, mio, mname = symm_cost(n, r, g)
        for label, cost, io, flops, W, note in (
                ("SYRK  4096x4096 (lower)", sc, sio, n * n * k, n * n * k / 2, "gemm_t, lower blocks only"),
                ("TRMM  4096x4096x4096", tc, tio, n * n * r, n * n * r / 2, tname),
                ("SYMM  4096x4096x4096", mc, mio, 2 * n * n * r, n * n * r, f"half transpose + {mname}")):
            lb = bound(W, g.h * g.w, g.mem)
            print(f"   {label:26s} {g.h:3d}x{g.w:<3d} makespan {cost:10.0f} util {100*eff(cost, flops, g):5.1f}% "
                  f"I/O {io:8.0f} ({io/lb:5.1f}x bound)  [{note}]")
    print("\nFactorizations")
    for g in groups:
        for n in (4096, 8192):
            lu = lu_search(n, g)
            if lu:
                print(f"   LU    n={n:5d} {g.h:3d}x{g.w:<3d} makespan {lu['cost']:10.0f} util {100*lu['util']:5.1f}% "
                      f"I/O {lu['io']:8.0f} ({lu['ratio']:5.1f}x bound)  [c={lu['c']} B={lu['B']} {lu['layout']}, panel {100*lu['panel']/lu['cost']:.0f}%]")
            else:
                print(f"   LU    n={n:5d} {g.h:3d}x{g.w:<3d} infeasible")
            qr = caqr_search(n, g)
            if qr:
                print(f"   CAQR  n={n:5d} {g.h:3d}x{g.w:<3d} makespan {qr['cost']:10.0f} util {100*qr['util']:5.1f}% "
                      f"I/O {qr['io']:8.0f} ({qr['ratio']:5.1f}x bound*)  [B={qr['B']}, TSQR trees {100*qr['tree']/qr['cost']:.0f}%]")
            else:
                print(f"   CAQR  n={n:5d} {g.h:3d}x{g.w:<3d} infeasible")
    print("   (* QR bound uses W = 2n^3/3 as a proxy; the Householder CDAG is not the GEMM cube)")
    print("\nSPD solve chain  A X = B  (n=4096, r=4096)")
    for g in groups:
        plans = spd_solve_chain(4096, 4096, g)
        for name, (cst, io) in sorted(plans.items(), key=lambda kv: kv[1][0]):
            print(f"   {g.h:3d}x{g.w:<3d} {name:48s} makespan {cst:10.0f}  I/O {io:8.0f}")
    print("\nShape axis (512x512 mesh)")
    g = DE.Group(512, 512, gamma=GAMMA)
    for label, cost, util, name in shape_axis(g):
        print(f"   {label:40s} makespan {cost:10.0f} util {100*util:5.1f}%  [{name}]")
