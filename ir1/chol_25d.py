import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""
2.5D Cholesky with cross-layer Schur accumulation.

Grid: h x w PEs tiled into c = c_r*c_c layers of h_l x w_l = h/c_r x w/c_c.  Every layer
holds a block-cyclic copy of the (lower) matrix -> memory x c.  Block size B, n/B steps.
Step k (trailing size t = n - kB):
   1. panel on layer (k mod c): chol_2d(B) then trsm_2d(t-B, B)        [one layer works, others idle]
   2. panel multicast to the other c-1 layers                           [cross-layer, words t*B/(h_l w_l) per PE]
   3. trailing update A_tt -= L L^T, split by k-slabs: layer l applies columns l*B/c..(l+1)*B/c
      of the panel to its copy -> partial Schur complements            [in-layer SYRK, rank B/c]
   4. the next panel column (t-B rows x B cols) is reduced across layers to its owner
      layer before step k+1                                             [cross-layer reduce]
Totals (words per PE): in-layer ~ n^2/sqrt(p c), cross-layer ~ 2 n^2 c/p -> optimal c ~ p^(1/3),
I/O ~ n^2/p^(2/3), the scaling of the 3(W/p)^(2/3) bound.  c = 1 is the 2D algorithm.
Layouts: 'interleaved' (cross-layer partners adjacent; in-layer broadcasts cross c_c/c_r
hops and need a color per layer residue) or 'blocked' (contiguous layers; cross-layer
traffic in phases under the color budget), as in analytic_3d_cost.
"""
import math
import dist_egraph as DE
import schedule_v4 as S4
import collectives as C
import layered_tri as LT
import explore_chol as X
from lower_bounds import bound, W_chol

INF = math.inf


def chol_25d_cost(h, w, c_r, c_c, B, n, g: DE.Group, layout="interleaved", lookahead=False):
    """lookahead: with c >= 2 the panel of step k+1 (on layer (k+1) mod c) runs concurrently
    with the trailing update of step k on the other layers; per step we then pay
    max(panel_{k+1}, update_k) instead of their sum (the panel layer's own update share is
    assumed to be absorbed by the other layers' slack)."""
    if h % c_r or w % c_c or n % B:
        return {"cost": INF, "why": "tiling"}
    c = c_r * c_c
    h_l, w_l = h // c_r, w // c_c
    p, p_l = h * w, h_l * w_l
    a, lk, gam = g.alpha, g.beta, g.gamma
    # memory: one block-cyclic copy of the lower triangle per layer + panel buffers
    mem = n * n / (2 * p_l) + 2 * n * B / p_l + B * B / p_l + 2 * B      # copy + panel buffers + diag block rows
    if mem > g.mem or B < max(h_l, w_l):
        return {"cost": INF, "why": "memory or B<grid"}
    gl = DE.Group(h_l, w_l, alpha=a, beta=lk, gamma=gam, mem=g.mem)
    saved = X.G; X.G = gl
    total = io = 0.0
    panel_t = inlayer_t = cross_t = 0.0
    overlap_saved = 0.0
    prev_update = 0.0
    # colors
    if layout == "interleaved":
        inlayer_colors = 2 * (c_r + c_c)              # row/col broadcasts, one color per layer residue
        cross_colors = 3
        hop_stretch = max(c_r, c_c)
        spacing = 1
        phases = 1
    else:
        inlayer_colors = 4
        avail = S4.COLOR_BUDGET - S4.COLOR_RESERVE - inlayer_colors
        concurrent = max(1, avail // S4.CHAIN_COLORS)
        cross_colors = S4.CHAIN_COLORS * min(concurrent, max(h_l, w_l))
        hop_stretch = 1
        spacing = max(h_l, w_l)
        phases = math.ceil(max(h_l, w_l) / concurrent) if c > 1 else 1
    colors = inlayer_colors + (cross_colors if c > 1 else 0)
    colors_ok = colors <= S4.COLOR_BUDGET - S4.COLOR_RESERVE
    steps = n // B
    for k in range(steps):
        t = n - k * B
        # 1. panel on one layer (serial for the whole machine unless overlapped by lookahead)
        cp, iop = LT.chol_2d(B)
        if t - B > 0:
            ct, iot = LT.trsm_2d(B, t - B)             # L21^T = L11^{-1} A21^T : TRSM with t-B right-hand sides
        else:
            ct, iot = 0.0, 0.0
        if cp == INF or ct == INF:
            X.G = saved; return {"cost": INF, "why": f"panel infeasible at step {k}"}
        this_panel = cp + ct
        if lookahead and c > 1 and k > 0:
            overlap_saved += min(this_panel, prev_update)   # hidden behind the previous step's update
        panel_t += this_panel; io += (iop + iot) / c
        if c > 1:
            # 2. panel multicast to the other layers
            words = t * B / p_l
            cross_t += (words * lk + spacing * (c_r + c_c) * a + C.STAGE) * phases
            io += words
        # 3. in-layer rank-(B/c) SYRK on the trailing t x t (lower half)
        if t > 0:
            slab = B / c
            flops = t * t * slab                        # ~ full update counted once for the lower triangle
            comp = gam * flops / p_l
            bw = (t / h_l) * slab + (t / w_l) * slab    # row + column broadcast of the slab per PE
            lat = (h_l + w_l) * hop_stretch * a + 2 * C.STAGE
            inlayer_t += comp + bw * lk + lat
            io += bw
            prev_update = comp + bw * lk + lat
        if c > 1 and t - B > 0:
            # 4. reduce the next panel column across the c layers to its owner
            words = (t - B) * B / p_l
            cross_t += (C.reduce_line(c, words) + spacing * (c_r + c_c) * a) * phases
            io += words * (1 - 1 / c)
    X.G = saved
    total = panel_t + inlayer_t + cross_t - overlap_saved
    util = (n ** 3 / 3) / (p * total / gam)
    lb = bound(W_chol(n), p, g.mem)
    return {"cost": total, "panel": panel_t, "inlayer": inlayer_t, "cross": cross_t, "io": io,
            "mem": mem, "colors": colors, "colors_ok": colors_ok, "util": util, "bound": lb,
            "ratio": io / lb, "c": c, "layer": (h_l, w_l), "B": B, "layout": layout}


def search(h, w, n, g, Bs=(32, 64, 128, 256, 512), objective="time", lookahead=False):
    rows = []
    for c_r in (1, 2, 4, 8):
        for c_c in (1, 2, 4, 8):
            for B in Bs:
                for layout in (("interleaved", "blocked") if c_r * c_c > 1 else ("blocked",)):
                    r = chol_25d_cost(h, w, c_r, c_c, B, n, g, layout, lookahead=lookahead)
                    if r["cost"] < INF and r["colors_ok"]:
                        rows.append(((c_r, c_c, B, layout), r))
    if not rows:
        return None, None, rows
    fastest = min(rows, key=lambda x: x[1]["cost"])
    ok = [x for x in rows if x[1]["cost"] <= 1.05 * fastest[1]["cost"]]
    lowio = min(ok, key=lambda x: x[1]["io"])
    return fastest, lowio, rows


if __name__ == "__main__":
    g0 = DE.Group(1, 1)
    print("2.5D Cholesky with layered Schur accumulation (gamma=1.5, S=12000)\n")
    for n in (4096, 8192, 16384):
        for (h, w) in ((64, 64), (128, 128), (64, 256), (256, 256)):
            g = DE.Group(h, w, gamma=1.5)
            fastest, lowio, rows = search(h, w, n, g)
            if fastest is None:
                print(f" n={n:5d} {h}x{w}: no feasible configuration"); continue
            two_d = [x for x in rows if x[0][0] * x[0][1] == 1]
            best2d = min(two_d, key=lambda x: x[1]["cost"]) if two_d else None
            print(f" n={n:5d} group {h:3d}x{w:<3d} (bound {fastest[1]['bound']:.0f} words/PE)")
            if best2d:
                r = best2d[1]
                print(f"    2D (c=1) B={best2d[0][2]:4d}            makespan {r['cost']:10.0f} util {100*r['util']:5.1f}%  I/O {r['io']:8.0f} ({r['ratio']:5.1f}x)  panel {100*r['panel']/r['cost']:4.0f}% inlayer {100*r['inlayer']/r['cost']:4.0f}%")
            for label, (cfg, r) in (("fastest", fastest), ("low-I/O (within 5%)", lowio)):
                c_r, c_c, B, layout = cfg
                print(f"    {label:20s} c={c_r*c_c:2d} ({c_r}x{c_c}) B={B:4d} {layout:11s} makespan {r['cost']:10.0f} util {100*r['util']:5.1f}%  "
                      f"I/O {r['io']:8.0f} ({r['ratio']:5.1f}x)  panel {100*r['panel']/r['cost']:4.0f}% inlayer {100*r['inlayer']/r['cost']:4.0f}% cross {100*r['cross']/r['cost']:4.0f}%  "
                      f"mem {r['mem']:6.0f} colors {r['colors']:2d}"
                      + (f"   -> {best2d[1]['cost']/r['cost']:.2f}x faster than 2D" if best2d else ""))
        print()
