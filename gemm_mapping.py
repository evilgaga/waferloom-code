"""
Mapping layer for the identity-only GEMM IR1 (gemm_egraph.py).

An algorithm-layer member is (c, tree): c k-slab partials, reduced by `tree` (reduce_tree.Node over the
c partials).  The mapping layer adds what the algorithm does not say:
  layers      c = c_r x c_c   how the c partials are laid on the mesh (each partial on one layer of PEs)
  inlayer     'local' | 'circ'  how one layer multiplies its slab (held locally / MeshGEMM-style ring)
  layout      'interleaved' | 'blocked'   physical placement of the layers
  placement   which layer holds every internal node of the tree = reduce_tree's holder choice; the reduce is
              a reduce-SCATTER (chunk j of C is reduced along the tree rotated so that layer j is its root)
c = 1 is the 2D family; its members (Cannon / MeshGEMM / SUMMA) are placement/schedule choices of the SAME
algorithm-layer member and are costed by schedule_v4.analytic_circulation_cost as before.

Cost = schedule_v4.analytic_3d_cost's in-layer part (unchanged) + a TREE-DERIVED cross-layer reduce-scatter
(replaces the fixed rows-then-columns term `_rs_spaced`), and the reduce's colors come from running the
fabric allocator on the c_r x c_c layer grid with L-shaped static routes (replaces the constant 2).
"""
from __future__ import annotations
import math, itertools
from typing import Dict, List, Tuple
import schedule_v4 as S4, collectives as COLL, fabric as F, reduce_tree as RT


def layer_pos(l: int, c_r: int, c_c: int, layout: str, h_l: int, w_l: int) -> Tuple[int, int]:
    r, cc = l // c_c, l % c_c
    return (r, cc) if layout == "interleaved" else (r * h_l, cc * w_l)


def rotate(tree: RT.Node, j: int, c: int, c_r: int = 1, c_c: int = 1) -> RT.Node:
    """the same shape re-placed so that chunk j's copy is rooted elsewhere: layer (r, col) -> (r ^ jr, col ^ jc)
    (reflections of the layer grid, distance-preserving) when both grid sides are powers of two, otherwise a
    translation mod the grid.  Only holders matter downstream (lo/hi are not used)."""
    jr, jc = j // c_c, j % c_c
    pw2 = lambda x: x & (x - 1) == 0
    def m(i):
        r, col = i // c_c, i % c_c
        r2 = (r ^ jr) if pw2(c_r) else (r + jr) % c_r
        c2 = (col ^ jc) if pw2(c_c) else (col + jc) % c_c
        return r2 * c_c + c2
    if tree.is_leaf: return RT.Node(m(tree.holder), m(tree.lo), m(tree.hi))
    ch = [rotate(x, j, c, c_r, c_c) for x in tree.children]
    return RT.Node(m(tree.holder), 0, c - 1, tuple(ch))


def tree_reduce_scatter_cost(tree: RT.Node, c: int, B_total: float, c_r: int, c_c: int, layout: str, h_l: int, w_l: int, hw: S4.HW) -> Dict:
    """c rotated copies of `tree`, chunk words b = B_total / c.  Edge child -> holder: alpha * hops + b * link
    + STAGE; a holder receives its children sequentially (nearest-first order of reduce_tree's term builder);
    the ramp port of every layer serialises everything it receives across the c copies.  Returns the makespan
    and the per-PE received words."""
    if c == 1: return {"cost": 0.0, "words": 0.0, "depth": 0}
    b = max(1.0, B_total / c)
    pos = {l: layer_pos(l, c_r, c_c, layout, h_l, w_l) for l in range(c)}
    dist = lambda x, y: abs(pos[x][0] - pos[y][0]) + abs(pos[x][1] - pos[y][1])
    port = {l: 0.0 for l in range(c)}       # ramp-port busy time per layer (shared by the c copies)
    best = 0.0
    for j in range(c):
        t = rotate(tree, j, c, c_r, c_c)
        def finish(n: RT.Node) -> float:
            if n.is_leaf: return 0.0
            k = [ch.holder for ch in n.children].index(n.holder)
            tcur = finish(n.children[k])
            for ch in list(reversed(n.children[:k])) + list(n.children[k + 1:]):
                head = finish(ch) + hw.alpha * dist(ch.holder, n.holder) + COLL.STAGE      # first word at the holder
                start_rx = max(head, port[n.holder]); end_rx = start_rx + b * hw.link_per_elem
                port[n.holder] = end_rx                                                   # ramp port busy for the chunk
                tcur = max(tcur, end_rx) + b * hw.gamma_for(1, int(b))                   # then the add
            return tcur
        best = max(best, finish(t))
    words = (c - 1) * b
    return {"cost": max(best, words * hw.link_per_elem), "words": words, "depth": tree.height()}


def reduce_colors(tree: RT.Node, c: int, c_r: int, c_c: int) -> int:
    """colors needed by the c rotated tree copies on the c_r x c_c layer grid with L-shaped (row-then-column)
    static routes, from the fabric allocator (segments that share a PE in different roles need different colors)"""
    if c == 1: return 0
    streams = []
    pos = lambda l: (l // c_c, l % c_c)
    for j in range(c):
        t = rotate(tree, j, c, c_r, c_c)
        for n in t.internal_nodes():
            for ch in n.children:
                if ch.holder == n.holder: continue
                src, dst = pos(ch.holder), pos(n.holder)
                path = []; y, x = src
                while x != dst[1]: nx = x + (1 if dst[1] > x else -1); path.append(((y, x), "E" if nx > x else "W")); x = nx
                while y != dst[0]: ny = y + (1 if dst[0] > y else -1); path.append(((y, x), "S" if ny > y else "N")); y = ny
                OPP = {"E": "W", "W": "E", "N": "S", "S": "N"}
                st = {}
                for i, (pe, d) in enumerate(path):
                    rx = {F.RAMP} if i == 0 else {OPP[path[i - 1][1]]}
                    st[pe] = F.R(rx, {d})
                st[dst] = F.R({OPP[path[-1][1]]}, {F.RAMP})
                streams.append((f"rs{j}_{ch.holder}to{n.holder}", st))
    f = F.Fabric(c_r, c_c)
    res = f.allocate([streams], auto_split=False)
    return len(f.colors) if res.get("ok", True) else 10 ** 6


def evaluate(c: int, tree: RT.Node, c_r: int, c_c: int, inlayer: str, layout: str, m: int, k: int, n: int, h: int, w: int, hw: S4.HW) -> Dict:
    if c == 1:
        r = S4.analytic_circulation_cost(h, w, max(h, w), 1, 1, 1, 1, "interleave", "interleave", m, k, n, hw)
        r.update({"c": 1, "tree": "-", "cross": 0.0, "reduce_colors": 0, "colors": 8}); return r
    r = S4.analytic_3d_cost(h, w, c_r, c_c, inlayer, m, k, n, hw, layout=layout)
    if r["cost"] == math.inf or not r.get("mem_ok", True): return dict(r, cost=math.inf, c=c, tree=tree.bracketing())
    h_l, w_l = h // c_r, w // c_c
    C_pe = (m / h_l) * (n / w_l)
    rs = tree_reduce_scatter_cost(tree, c, C_pe, c_r, c_c, layout, h_l, w_l, hw)
    rc = reduce_colors(tree, c, c_r, c_c)
    inl_colors = r.get("colors", 0) - (2 if layout == "interleaved" else 0)       # strip the model's fixed reduce colors
    colors = inl_colors + rc
    cost = r["cost"] - r["cross"] + rs["cost"]
    colors_ok = colors <= S4.COLOR_BUDGET - S4.COLOR_RESERVE
    return dict(r, cost=cost if colors_ok else math.inf, cross=rs["cost"], cross_fixed_model=r["cross"], colors=colors, reduce_colors=rc,
                colors_ok=colors_ok, c=c, tree=tree.bracketing(), depth=rs["depth"])


def search(m: int, k: int, n: int, h: int, w: int, hw: S4.HW, members=None, verbose=True):
    import gemm_egraph as GE
    members = members or GE.members(max_c=8, max_enum=4)
    rows = []
    for c, tree in members:
        if c == 1:
            rows.append(evaluate(1, tree, 1, 1, "circ", "interleaved", m, k, n, h, w, hw)); continue
        for c_r in (d for d in range(1, c + 1) if c % d == 0):
            c_c = c // c_r
            if h % c_r or w % c_c: continue
            for inlayer in ("circ", "local"):
                for layout in ("interleaved", "blocked"):
                    rows.append(evaluate(c, tree, c_r, c_c, inlayer, layout, m, k, n, h, w, hw) | {"c_r": c_r, "c_c": c_c, "inlayer": inlayer, "layout": layout})
    rows.sort(key=lambda r: r["cost"])
    return rows


if __name__ == "__main__":
    hw = S4.HW(alpha=1, link=1, gamma=0.5, mem=24000, tile_gamma=True, step_overhead=700, dtype="f16")
    rows = search(4096, 4096, 4096, 256, 256, hw)
    feas = [r for r in rows if r["cost"] < math.inf]
    print(f"256^2 PEs, 4096^3 f16: {len(rows)} (member x mapping) points, {len(feas)} feasible")
    print(f"{'c':>2} {'layers':>6} {'inlayer':>7} {'layout':>11} {'cost':>8} {'cross':>7} {'fixed':>7} {'colors':>6} {'mem':>6}  tree")
    seen = 0
    for r in feas[:12]:
        print(f"{r['c']:>2} {str(r.get('c_r','-'))+'x'+str(r.get('c_c','-')):>6} {r.get('inlayer','-'):>7} {r.get('layout','-'):>11} {r['cost']/1e3:7.0f}k {r['cross']:7.0f} {r.get('cross_fixed_model',0):7.0f} {r['colors']:>6} {r['mem']:6.0f}  {r['tree']}")
    print("\nbest feasible point per c (algorithm-layer member = c + tree; mapping = layers/inlayer/layout):")
    for c in (1, 2, 4, 8):
        rs = [r for r in feas if r["c"] == c]
        if not rs: print(f"  c={c}: none feasible"); continue
        r = rs[0]
        print(f"  c={c}: {r['cost']/1e3:6.0f}k  layers {r.get('c_r','-')}x{r.get('c_c','-')} {r.get('inlayer','-')} {r.get('layout','-')}  colors {r['colors']}  mem {r['mem']:.0f}  cross {r['cross']:.0f}  tree {r['tree']}")
    shipped = [r for r in feas if r["c"] == 4 and r.get("c_r") == 2 and r.get("inlayer") == "circ" and r.get("layout") == "interleaved" and r["tree"] == "(*(*0+1)+(*2+3))"]
    if shipped:
        r = shipped[0]; print(f"  shipped (CS-3 measured 425,994): rank {feas.index(r)+1}/{len(feas)}  {r['cost']/1e3:.0f}k  colors {r['colors']}  cross {r['cross']:.0f} (fixed-term model {r['cross_fixed_model']:.0f})")
    # the shipped configuration: c=4 (2x2) circ interleaved with the rows-then-columns pair reduce
    ship = [r for r in feas if r["c"] == 4 and r.get("c_r") == 2 and r.get("inlayer") == "circ" and r.get("layout") == "interleaved"]
    print("\nc=4 (2x2) circ interleaved, all 4-leaf trees, best 5 and worst 3 by cross-layer cost:")
    ship.sort(key=lambda r: r["cross"])
    for r in ship[:5] + ship[-3:]: print(f"   cross {r['cross']:6.0f}  colors {r['colors']:2d}  depth {r['depth']}  {r['tree']}")
