import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Allreduce of a B-word vector over an h x w grid as a block DAG (2026-12-01): the reduce/broadcast primitive on its
own, for the comparison with CereBench (LLNL) chain / ring / XY two-phase allreduce and the HPDC'24 collectives.

    python compiler/gen_allreduce.py --grid 16x16 --B 256 --tree chain|binary|bine|kary3|searched [--col-tree ...] --arch hw --out DIR

The structure is X-Y two-phase: (1) every row reduces along --tree into the row's holder, (2) the row holders reduce
along the column with --col-tree (default: the same family) into the grid root, (3) the root's block is broadcast to
every PE (the scheduler derives the row cast to the anchors and the column casts; the receivers land it with the
`copy` tile kernel).  The reduction steps are `add` tile kernels, so a received operand streams straight into the
@fadds (the RECVADD fusion of Section 6).  `searched` runs reduce_tree_search with cost_dag of this very DAG as the
cost of a candidate, separately for the row phase (P = w) and the column phase (P = h).
Stores: X(y, x) = a random B-vector per PE; every PE's expected block is the grid sum."""
import sys, argparse, json
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np
import blockdag as BD, dataflow as DF, reduce_tree as RT, reduce_tree_search as RS, gen_lean, check_package as CP, make_initial_store as MIS

NAMED = {"chain": lambda P: RT.chain(0, P - 1, 0), "chain_mid": lambda P: RT.chain(0, P - 1, P // 2), "binary": lambda P: RT.binary(0, P - 1, "left"),
         "bine": lambda P: RT.bine_line(0, P - 1), "kary3": lambda P: RT.kary(0, P - 1, 3), "twolevel2": lambda P: RT.twolevel(P, 2)}


def allreduce_dag(h, w, row_tree, col_tree):
    g = BD.BlockDAG("allreduce"); X = lambda y, x: ("X", y, x)
    g.input(*[X(y, x) for y in range(h) for x in range(w)])
    def reduce_into(tree, blk_of):
        """post-order: every child subtree is reduced into its holder, then added into the node's holder"""
        for nd in tree.internal_nodes_postorder() if hasattr(tree, "internal_nodes_postorder") else _postorder(tree):
            for c in nd.children:
                if c.holder != nd.holder: g.op("add", [blk_of(nd.holder), blk_of(c.holder)], [blk_of(nd.holder)], 1.0)
    for y in range(h): reduce_into(row_tree, lambda x, y=y: X(y, x))
    rx = row_tree.holder
    reduce_into(col_tree, lambda y: X(y, rx))
    root = X(col_tree.holder, rx)
    for y in range(h):
        for x in range(w):
            if X(y, x) != root: g.op("copy", [root], [X(y, x)], 1.0)
    return g, root


def _postorder(t):
    out = []
    def rec(n):
        for c in n.children: rec(c)
        if n.children: out.append(n)
    rec(t); return out


def build(h, w, B, row_tree, col_tree, arch, out, title=None):
    g, root = allreduce_dag(h, w, row_tree, col_tree)
    place = lambda blk: (blk[1], blk[2])
    S = BD.schedule(g, h, w, place, 1, name=title or f"allreduce {h}x{w} B={B} row {row_tree.bracketing()} col {col_tree.bracketing()}", shapes={"X": (1, B)})
    BD.tiles_for(S, ["add", "copy"])
    rng = np.random.default_rng(0); vals = {(y, x): rng.standard_normal((1, B)).astype(np.float32) for y in range(h) for x in range(w)}
    total = sum(vals.values())
    mats = {"X": lambda i, j: vals[(i, j)]}
    want = lambda blk: total
    extra = lambda out_, tables, stores, info: MIS.write_stores(S, mats, want, out_, 1, "allreduce")
    gen_lean.build(S, out, arch, "allreduce", B, extra=extra, mode="segments")
    CP.check(out, h, w)
    return S


def cost_of(h, w, B, row_tree, col_tree):
    import cost_dag as CD
    g, _ = allreduce_dag(h, w, row_tree, col_tree)
    S = BD.schedule(g, h, w, lambda blk: (blk[1], blk[2]), 1, shapes={"X": (1, B)}); BD.tiles_for(S, ["add", "copy"])
    return CD.simulate(S, 10, 1, 30, relay=False, HOP_PT=5, contention=True)


def searched(h, w, B, iters=300):
    """row tree over P = w, then column tree over P = h, each by reduce_tree_search with this DAG's cost"""
    base_col = NAMED["chain"](h)
    rn, rt, rc, rows = RS.search(w, lambda t: cost_of(h, w, B, t, base_col), B, local_iters=iters, verbose=False)
    cn, ct, cc, cols = RS.search(h, lambda t: cost_of(h, w, B, rt, t), B, local_iters=iters, verbose=False)
    return rt, ct, {"row": rn, "col": cn, "cost": cc, "row_families": rows, "col_families": cols}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--grid", default="8x8"); ap.add_argument("--B", type=int, default=256)
    ap.add_argument("--tree", default="chain"); ap.add_argument("--col-tree", dest="col_tree", default=None)
    ap.add_argument("--arch", choices=["sim", "hw"], default="hw"); ap.add_argument("--out", required=True); ap.add_argument("--iters", type=int, default=300)
    a = ap.parse_args(); h, w = map(int, a.grid.split("x")); arch = "wse3-hw" if a.arch == "hw" else "wse3-sim-1.4"
    if a.tree == "searched":
        rt, ct, info = searched(h, w, a.B, a.iters)
        print("searched: row", info["row"], "col", info["col"], "model", round(info["cost"]))
        for k, v in sorted(info["row_families"].items(), key=lambda kv: kv[1])[:6]: print(f"   row family {k:36s} {v:9.0f}")
    else:
        rt = NAMED[a.tree](w); ct = NAMED[a.col_tree or a.tree](h)
    S = build(h, w, a.B, rt, ct, arch, a.out)
    json.dump({"row": RS.tree_json(rt), "col": RS.tree_json(ct), "row_bracketing": rt.bracketing(), "col_bracketing": ct.bracketing(), "model": cost_of(h, w, a.B, rt, ct)},
              open(f"{a.out}/trees.json", "w"), indent=1)
    print(f"allreduce {h}x{w} B={a.B}: row {rt.bracketing()}  col {ct.bracketing()}  model {cost_of(h, w, a.B, rt, ct):.0f}")
