import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))
"""
IR2 v0.2 experiment: how does the group size change the substitution-vs-inversion
picture?  Mesh 16x16 (256 PEs).  Group grids: 1x1 (one 16x16 group runs every op),
2x2 (4 groups of 8x8), 4x4 (16 groups of 4x4), 8x8 (64 groups of 2x2), 16x16 (v0.1).
Block depth 1..3 (2x2 .. 8x8 blocks), tile = 64x64 fp32, 1 rhs column... use r=64 too.
"""
import json, random
import numpy as np
from egglog import EGraph

from trsm_egraph import Mat, solve, inv, lblock, vblock, block, build_rules
from dag import from_egglog_expr, lower
import test_dags as T
from mapped_v2 import Mesh, group_grid, layout_group_cyclic, map_dag2, simulate2

T.TILE = 64
T.NRHS = 64


def variants(eg, shapes, coords, root_e, n_samples=300):
    """min-FLOP (substitution) / max-FLOP (inversion-heavy) / default extraction, lowered."""
    best = worst = None
    for s in range(n_samples):
        d = lower(T.sample_dag(eg, shapes, coords, s))
        f = d.metrics()["flops"]
        if best is None or f < best[0]: best = (f, d)
        if worst is None or f > worst[0]: worst = (f, d)
    sub = lower(from_egglog_expr(root_e, shapes, coords))     # pure substitution
    return {"substitution": sub, "inversion-heavy": worst[1]}


def main():
    import sys
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    mesh = Mesh(16, 16, alpha=alpha)
    print(f"mesh {mesh.P}x{mesh.Q}, tile {T.TILE}x{T.TILE}, rhs cols {T.NRHS}, "
          f"alpha={mesh.alpha} beta={mesh.beta} gamma={mesh.gamma}\n")
    for depth in (1, 2, 3):
        root_e, shapes, coords, vals = T.inst(depth)
        eg, root = T.saturate(root_e)
        ref = from_egglog_expr(root_e, shapes, coords).evaluate(vals)
        vs = variants(eg, shapes, coords, root_e)
        nb = 2 ** depth
        print(f"=== {nb}x{nb} blocks ({nb*T.TILE}x{nb*T.TILE} matrix) ===")
        print(f"   {'group grid':11s} {'group':7s} | " + " | ".join(f"{k:>34s}" for k in vs))
        print(f"   {'':11s} {'':7s} | " + " | ".join(f"{'makespan':>9s} {'msgs':>4s} {'colors':>6s} {'mem/PE':>7s} {'ok':>3s}" for _ in vs))
        for G in (1, 2, 4, 8, 16):
            grid = group_grid(mesh, G, G)
            lay = layout_group_cyclic(grid)
            cells = []
            for name, d in vs.items():
                md = map_dag2(d, mesh, lay)
                x = simulate2(md, vals)
                m = md.metrics()
                ok = np.allclose(x, ref)
                flag = ("ok" if ok else "FAIL") + ("" if m["colors_ok"] else "!c") + ("" if m["mem_ok"] else "!m")
                cells.append(f"{m['makespan']:9.0f} {m['msgs']:4d} {m['colors']:6d} {m['mem_words_per_pe']:7.0f} {flag:>3s}")
            g = grid[0][0]
            print(f"   {G}x{G:<9d} {g.h}x{g.w:<5d} | " + " | ".join(cells))
        fl = {k: d.metrics()["flops"] for k, d in vs.items()}
        print(f"   flops: " + ", ".join(f"{k}={v:.2e}" for k, v in fl.items()) + "\n")


if __name__ == "__main__":
    main()
