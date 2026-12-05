"""
layering.py -- 2.5D layering and reduction trees as a TRANSFORMATION of block DAGs + a placement rule (2026-11-26).

The generic scheduler (blockdag.schedule) is owner-computes: every update of a block runs at the block's home, so
a sum over k is serialised there and no reduction tree ever appears.  2.5D (Solomonik) and reduction trees are
not scheduler features: they are a rewrite of the equations plus a placement of the new blocks:

    rewrite   the t-th in-place update of block A_ij (an op with A_ij among both ins and outs, e.g. gemm/syrk/
              gemm_sub) accumulates into a PARTIAL block P<l>_ij instead, l = layer(t) = t % c ("mod": layers
              interleave in time, right for right-looking factorisations) or t // ceil(T/c) ("div": contiguous
              k ranges, the classic 2.5D GEMM);
              before the first non-update read of A_ij that follows (or at the end for outputs), the partials
              are folded back with in-place adds following a reduce_tree over the layers 0..c-1 (chain /
              binary / kary / bine_line / twolevel: the same families as the GEMV trees), the root partial is
              then added to A_ij.  The updates already carry their sign (gemm: C -= A B^T), so every fold is an
              `add`, which the carrier runs as ADD / RECVADD / ADDFWD (stream_fuse) exactly like the GEMV trees.
    placement P<l>_ij lives at home(A_ij) shifted by l*(dh, dw) on the torus of the grid; the shift is a search
              parameter (dh = h/c spreads the layers over the rows).

    layer_reduce(g, c, tree, mode) -> BlockDAG         shifted_home(place, h, w, c, dh, dw) -> placement
    search(alg, nb, b, h, w, ...) -> rows sorted by the DAG cost model (calibration_v2), each row checked for
              correctness in numpy against the unlayered schedule's result
    python layering.py --alg chol --grid 8x8 --n 64 --b 8
"""
from __future__ import annotations
# Ranking model for layer / 2.5D decisions (2026-11-28, batch-2b A3): CS-3 measured 2D 68,701 vs 2.5D 70,458 cycles for
# chol n=64 8x8; the lean constants (HOP 10, LINK_W 1, TASK 30, HOP_PT 5, contention) predict the same order (36,473 vs
# 36,858) while calib2 predicts the reverse (34,905 vs 30,533).  calib2's 2.5D communication gain is overestimated, so
# candidates are ranked by "lean"; calib2 stays in the table for the 2D decisions it is calibrated on.
RANK = "silicon"          # 2026-12-03: the constant set fitted on the nine CS-3 dense points (cost_dag.SILICON, measured tile costs)
import os as _os, sys
_ROOT = _os.path.dirname(_os.path.abspath(__file__)); sys.path.insert(0, _ROOT); sys.path.insert(0, _os.path.join(_ROOT, "compiler"))
import math, itertools, json
from typing import Dict, List, Tuple, Callable, Optional
import numpy as np
import blockdag as BD, dataflow as DF, reduce_tree as RT

UPDATE_OPS = {"gemm", "gemm_nt", "gemm_sub", "gemm_add", "syrk"}      # in-place accumulations that may be layered


def tree_family(name: str, c: int) -> RT.Node:
    if c == 1: return RT.leaf(0)
    if name == "chain": return RT.chain(0, c - 1, 0)
    if name == "binary": return RT.binary(0, c - 1, "left")
    if name == "kary3": return RT.kary(0, c - 1, 3, "mid") if c > 2 else RT.binary(0, c - 1, "left")
    if name == "bine": return RT.bine_line(0, c - 1, "left")
    if name == "twolevel2": return RT.twolevel(c, 2) if c % 2 == 0 and c > 2 else RT.binary(0, c - 1, "left")
    raise ValueError(name)


def fold_sequence(tree: RT.Node) -> List[Tuple[int, int]]:
    """post-order in-place adds (holder += child) that realise the tree; the root's holder ends with the sum"""
    out = []
    def rec(n):
        if n.is_leaf: return
        for ch in n.children: rec(ch)
        for ch in n.children:
            if ch.holder != n.holder: out.append((n.holder, ch.holder))
    rec(tree); return out


def layer_reduce(g: BD.BlockDAG, c: int, tree: RT.Node, mode: str = "mod", update_ops=UPDATE_OPS, b: int = 8) -> BD.BlockDAG:
    """the rewrite.  c == 1 returns an equivalent copy."""
    if c == 1:
        g2 = BD.BlockDAG(g.name); g2.input(*g.inputs)
        for o in g.ops: g2.op(o.name, o.ins, o.outs, o.flops)
        return g2
    # 1. which ops update which block, in program order
    upd: Dict[Tuple, List[int]] = {}
    for o in g.ops:
        if o.name in update_ops and len(o.outs) == 1 and o.outs[0] in o.ins: upd.setdefault(o.outs[0], []).append(o.idx)
    layer_of: Dict[int, int] = {}
    for bk, idxs in upd.items():
        T = len(idxs)
        for t, oi in enumerate(idxs): layer_of[oi] = (t % c) if mode == "mod" else (t // max(1, math.ceil(T / c)))
    folds = fold_sequence(tree); root = tree.holder
    g2 = BD.BlockDAG(f"{g.name}_c{c}_{mode}_{tree.bracketing()}")
    g2.input(*g.inputs)
    pname = lambda l: f"P{l}"
    # every partial block that will be used starts as an (all-zero) input
    used_layers: Dict[Tuple, set] = {bk: {layer_of[oi] for oi in idxs} for bk, idxs in upd.items()}
    for bk, ls in used_layers.items():
        for l in ls: g2.input((pname(l), bk[1], bk[2]))
    reduced: set = set()
    def reduce_now(bk):
        if bk in reduced or bk not in used_layers: return
        reduced.add(bk); ls = used_layers[bk]
        P = lambda l: (pname(l), bk[1], bk[2])
        for dst, src in folds:
            if src not in ls: continue                      # a layer with no update holds zero: skip the add
            if dst not in ls: ls.add(dst)                   # folding into an unused holder: it starts at zero (declared below)
            if P(dst) not in g2.inputs: g2.input(P(dst))
            g2.op("add", [P(dst), P(src)], [P(dst)], flops=float(b * b))
        rt = root if root in ls else next(iter(sorted(ls)))
        if len(ls) == 1 and root not in ls: rt = next(iter(ls))
        g2.op("add", [bk, P(rt)], [bk], flops=float(b * b))
    for o in g.ops:
        if o.idx in layer_of:
            l = layer_of[o.idx]; bk = o.outs[0]; P = (pname(l), bk[1], bk[2])
            ins = [P if x == bk else x for x in o.ins]
            g2.op(o.name, ins, [P], o.flops)
            continue
        for x in o.ins:
            if x in upd and x not in reduced: reduce_now(x)       # first non-update read: fold the partials in first
        for x in o.outs:
            if x in upd and x not in reduced: reduce_now(x)       # (a later overwrite: fold before, keeps semantics)
        g2.op(o.name, o.ins, o.outs, o.flops)
    for bk in upd:                                                  # outputs never read again: fold at the end
        reduce_now(bk)
    return g2


def shifted_home(place: Callable, h: int, w: int, dh: int, dw: int) -> Callable:
    """partial P<l> of block (i, j) lives at home((A, i, j)) shifted by l * (dh, dw) on the torus"""
    def home(blk):
        nm = blk[0]
        if nm.startswith("P") and nm[1:].isdigit():
            l = int(nm[1:]); y, x = place((("A",) + tuple(blk[1:])))
            return ((y + l * dh) % h, (x + l * dw) % w)
        return place(blk)
    return home


# ----------------------------------------------------------------------------------------------- search
def _mats(alg, n, b, rng):
    blk = lambda M: (lambda i, j: M[i*b:(i+1)*b, j*b:(j+1)*b])
    zero = lambda i, j: np.zeros((b, b), np.float32)
    if alg == "chol":
        G = rng.standard_normal((n, n)).astype(np.float32); A = (G @ G.T + n * np.eye(n)).astype(np.float32); m = {"A": blk(A)}
    elif alg == "lu":
        A = (rng.standard_normal((n, n)) + n * np.eye(n)).astype(np.float32); m = {"A": blk(A)}
    elif alg == "trsm":
        Lm = (np.tril(rng.standard_normal((n, n))) + n * np.eye(n)).astype(np.float32); B = rng.standard_normal((n, n)).astype(np.float32); m = {"L": blk(Lm), "B": blk(B)}
    else:
        A = rng.standard_normal((n, n)).astype(np.float32); B = rng.standard_normal((n, n)).astype(np.float32); m = {"A": blk(A), "B": blk(B), "C": zero}
    for l in range(16): m[f"P{l}"] = zero
    m["P"] = zero
    return m


KERNELS = {"chol": ["chol", "trsmrt", "gemm", "syrk"], "lu": ["lu", "trsm_lu", "trsm_ru", "gemm_sub"], "trsm": ["trsm", "gemm_sub"], "gemm": ["gemm_add"]}
DAGS = {"chol": lambda nb, b: BD.cholesky_dag(nb, b), "lu": BD.lu_dag, "trsm": lambda nb, b: BD.trsm_dag(nb, nb, b), "gemm": lambda nb, b: BD.gemm_dag(nb, nb, nb, b)}


def evaluate(alg, g, h, w, b, place, ref=None, mats=None):
    import cost_dag as CD, make_initial_store as MIS
    S = BD.schedule(g, h, w, place, b, name=g.name); ok, why = S.verify(); assert ok, why
    BD.tiles_for(S, KERNELS[alg], b)
    cost = CD.simulate(S, 5, 0.5, 5, relay=False, HOP_PT=1, contention=True, SEG=40)
    lean = CD.simulate(S, 10, 1, 30, relay=False, HOP_PT=5, contention=True)
    ts = CD.TILE_SCALE; CD.TILE_SCALE = CD.SILICON["TILE_SCALE"]
    try: silicon = CD.simulate(S, **{k: v for k, v in CD.SILICON.items() if k != "TILE_SCALE"})
    finally: CD.TILE_SCALE = ts
    mc, words = BD.comm_volume(S)
    err = None
    if ref is not None:
        val = MIS.run_numpy(S, mats)
        err = max(float(np.abs(val[bk] - ref[bk]).max()) for bk in ref if bk in val and not bk[0].startswith("P"))
    res = BD.resource_estimate(S, b)          # the memory decision: an unrolled program that does not fit is not a candidate
    return {"steps": len(S.steps), "multicasts": mc, "dest_words": words, "calib2": round(cost), "lean": round(lean), "silicon": round(silicon), "ops": len(g.ops), "err": err,
            "mem_kb": res["mem_kb"], "fits": res["feasible"]}, S


def search(alg: str, nb: int, b: int, h: int, w: int, layers=(1, 2, 4), trees=("chain", "binary", "kary3", "bine"), modes=("mod", "div"), shifts=None, place_kind="cyclic", check=True):
    """place_kind: one placement name, or a comma list / "all" to search the placement families too (the reference
    for the numpy check is always the cyclic unlayered schedule)."""
    g0 = DAGS[alg](nb, b)
    kinds = list(DF.PLACEMENTS) if place_kind == "all" else place_kind.split(",")
    rng = np.random.default_rng(0); mats = _mats(alg, nb * b, b, rng)
    import make_initial_store as MIS
    S0 = BD.schedule(g0, h, w, DF.cyclic_home(h, w), b); BD.tiles_for(S0, KERNELS[alg], b); ref = MIS.run_numpy(S0, mats)
    rows = []
    for pk in kinds:
        if pk == "blocked" and (nb % h or nb % w): continue
        base = DF.placement(pk, h, w, nb)
        r, _ = evaluate(alg, layer_reduce(g0, 1, RT.leaf(0), "mod"), h, w, b, base, ref if check else None, mats)
        rows.append({"place": pk, "c": 1, "tree": "-", "mode": "-", "shift": "-", **r})
        for c in layers:
            if c == 1: continue
            sh = shifts or sorted({(h // c, 0), (1, 0), (0, max(1, w // c)), (h // c, w // c)} - {(0, 0)})
            for mode in modes:
                for tname in trees:
                    tree = tree_family(tname, c)
                    g = layer_reduce(g0, c, tree, mode, b=b)
                    for (dh, dw) in sh:
                        r, _ = evaluate(alg, g, h, w, b, shifted_home(base, h, w, dh, dw), ref if check else None, mats)
                        rows.append({"place": pk, "c": c, "tree": tree.bracketing(), "family": tname, "mode": mode, "shift": f"({dh},{dw})", **r})
    rows.sort(key=lambda r: r[RANK])
    return rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--alg", default="chol"); ap.add_argument("--grid", default="8x8"); ap.add_argument("--n", type=int, default=64); ap.add_argument("--b", type=int, default=8)
    ap.add_argument("--layers", default="1,2,4"); ap.add_argument("--trees", default="chain,binary,kary3,bine"); ap.add_argument("--modes", default="mod,div"); ap.add_argument("--place", default="cyclic")
    ap.add_argument("--out", default=None); ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--blocks", default=None, help="comma list of block sizes b to search as well (n must be a multiple; nb >= grid for cyclic)")
    a = ap.parse_args(); h, w = map(int, a.grid.split("x"))
    rows = []
    for b in ([int(x) for x in a.blocks.split(",")] if a.blocks else [a.b]):
        if a.n % b or a.n // b < max(h, w): print(f"b={b}: skipped (n % b != 0 or nb < grid)"); continue
        rs = search(a.alg, a.n // b, b, h, w, tuple(int(x) for x in a.layers.split(",")), tuple(a.trees.split(",")), tuple(a.modes.split(",")), place_kind=a.place, check=not a.no_check)
        for r in rs: r["b"] = b
        rows += rs
    rows.sort(key=lambda r: r[RANK])
    print(f"{a.alg} {a.grid} n={a.n}: {len(rows)} candidates over b in {sorted({r['b'] for r in rows})}, ranked by the {RANK} model (lower is better; calib2 shown beside it); err = numpy vs unlayered schedule of the same b")
    print(f"{'b':>3s} {'place':11s} {'c':>2s} {'mode':5s} {'shift':7s} {'tree':24s} {'ops':>5s} {'steps':>5s} {'mcast':>6s} {'dwords':>7s} {'calib2':>8s} {'lean':>8s} {'err':>8s}")
    for r in rows[:25]:
        print(f"{r['b']:3d} {r['place']:11s} {r['c']:2d} {r['mode']:5s} {r['shift']:7s} {r['tree'][:24]:24s} {r['ops']:5d} {r['steps']:5d} {r['multicasts']:6d} {r['dest_words']:7d} {r['calib2']:8d} {r['lean']:8d} {('%.1e' % r['err']) if r['err'] is not None else '-':>8s}")
    if a.out: json.dump(rows, open(a.out, "w"), indent=1)
