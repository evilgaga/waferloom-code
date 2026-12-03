"""
Tests for IR1 (block DAG) and IR2 (mapped DAG).

 T1  every op the saturated e-graph contains is representable in IR1
 T2  every hand-written target term + default extractions export to IR1 and evaluate
     to the numpy reference; shared sub-terms are single nodes (sharing)
 T3  200 random DAG-consistent terms sampled from the saturated e-graph (2x2 and 4x4)
     export, lower to tile level, and evaluate correctly  (lowering completeness)
 T4  mapping + mesh simulation with data-locality enforcement reproduces the
     reference for substitution / inversion / mixed variants, two layouts
 T5  negative: a deleted comm edge and an undersized PE memory are both caught
 T6  scaling: depth 3..5 (8x8..32x32 tiles) export + lower + map, node counts and
     alpha-beta-gamma metrics
"""
from __future__ import annotations
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys as _sys; _sys.path.insert(0, _ROOT); _sys.path.insert(0, _os.path.join(_ROOT, "ir1"))

import json, random, time
import numpy as np
from egglog import EGraph, eq

from trsm_egraph import (Mat, solve, inv, neg, lblock, vblock, block,
                         build_rules, inst_2x2, inst_4x4)
from dag import DAG, from_egglog_expr, lower, TILE_OPS, STRUCT_OPS
from mapped import Mesh, map_dag, simulate, layout_2d_cyclic, layout_1d_row, LocalityError

rng = np.random.default_rng(0)
TILE = 2      # scalar size of a leaf tile
NRHS = 1      # right-hand-side columns


# ----------------------------------------------------------------------------
# Instances with leaf shapes / coordinates / numeric values
# ----------------------------------------------------------------------------
def rand_lower(n):
    A = rng.standard_normal((n, n))
    return np.tril(A) + n * np.eye(n)


def inst(depth):
    """2^depth x 2^depth block lower-triangular system, leaves of size TILE."""
    shapes, coords, values = {}, {}, {}
    cnt = [0]

    def leaf(prefix, i, j, mat):
        cnt[0] += 1
        name = f"{prefix}{cnt[0]}"
        shapes[name] = mat.shape; coords[name] = (i, j); values[name] = mat
        return Mat(name)

    def lower_(d, i0, j0):           # lower-triangular block, top-left tile (i0,j0)
        if d == 0:
            return leaf("l", i0, j0, rand_lower(TILE))
        h = 2 ** (d - 1)
        return lblock(lower_(d - 1, i0, j0), full(d - 1, i0 + h, j0), lower_(d - 1, i0 + h, j0 + h))

    def full(d, i0, j0):
        if d == 0:
            return leaf("m", i0, j0, rng.standard_normal((TILE, TILE)))
        h = 2 ** (d - 1)
        return block(full(d - 1, i0, j0), full(d - 1, i0, j0 + h),
                     full(d - 1, i0 + h, j0), full(d - 1, i0 + h, j0 + h))

    def rhs(d, i0):
        if d == 0:
            return leaf("b", i0, 0, rng.standard_normal((TILE, NRHS)))
        h = 2 ** (d - 1)
        return vblock(rhs(d - 1, i0), rhs(d - 1, i0 + h))

    root = solve(lower_(depth, 0, 0), rhs(depth, 0))
    return root, shapes, coords, values


def reference(dag, values):
    """numpy reference: assemble L and B from the *input* term structure."""
    return dag.evaluate(values)


def saturate(root_expr, iters=40):
    eg = EGraph()
    for r in build_rules():
        eg.register(r)
    root = eg.let("root", root_expr)
    for _ in range(iters):
        if not eg.run(1).updated:
            break
    return eg, root


# ----------------------------------------------------------------------------
# Random DAG-consistent term sampling straight from the serialized e-graph
# ----------------------------------------------------------------------------
OPMAP = {"solve": "TRSM", "inv": "INV", "neg": "NEG", "· * ·": "GEMM", "· + ·": "ADD",
         "· - ·": "SUB", "vblock": "VSTACK", "lblock": "LBLOCK", "block": "BLOCK"}


def sample_dag(eg, shapes, coords, seed) -> DAG:
    j = json.loads(eg._serialize().to_json())
    nodes = j["nodes"]
    cls_of = {nid: n["eclass"] for nid, n in nodes.items()}
    by_cls = {}
    for nid, n in nodes.items():
        by_cls.setdefault(n["eclass"], []).append(n)
    pointed = {cls_of[c] for n in nodes.values() for c in n["children"]}
    rootc = [c for c in by_cls if c not in pointed][0]
    r = random.Random(seed)
    dag = DAG()
    choice = {}

    def build(c):
        if c in choice:
            return choice[c]
        n = r.choice(by_cls[c])
        op = n["op"].strip('"')
        if op == "Mat":
            name = by_cls[cls_of[n["children"][0]]][0]["op"].strip('"')
            out = dag.leaf(name, shapes[name], coords[name])
        else:
            kids = [build(cls_of[ch]) for ch in n["children"]]
            out = dag.make(OPMAP[op], *kids)
        choice[c] = out
        return out
    dag.root = build(rootc)
    return dag


# ----------------------------------------------------------------------------
def main():
    ok_all = True

    # ---------------- T1: representability of every e-graph op --------------------
    root2, sh2, co2, va2 = inst(1)
    eg2, r2 = saturate(root2)
    j = json.loads(eg2._serialize().to_json())
    ops = {n["op"] for n in j["nodes"].values() if not n["op"].startswith('"')}
    unmapped = ops - set(OPMAP) - {"Mat"}
    print(f"T1 e-graph ops: {sorted(ops)}  unmapped: {unmapped or 'none'}")
    ok_all &= not unmapped

    # ---------------- T2: targets + default extraction, sharing -------------------
    print("\nT2 export + evaluate (2x2 numeric example from the earlier discussion)")
    L11 = np.array([[1, 0], [2, 1.]]); L21 = np.array([[1, 1], [0, 2.]]); L22 = np.array([[1, 0], [1, 1.]])
    vals = {"L11": L11, "L21": L21, "L22": L22, "B1": np.array([[1.], [4.]]), "B2": np.array([[6.], [9.]])}
    shapes = {k: v.shape for k, v in vals.items()}
    coords = {"L11": (0, 0), "L21": (1, 0), "L22": (1, 1), "B1": (0, 0), "B2": (1, 0)}
    root_e, targets = inst_2x2()
    eg, root = saturate(root_e)
    ref = from_egglog_expr(root_e, shapes, coords).evaluate(vals)
    print(f"   reference X = {ref.ravel()}")
    for label, t in list(targets.items()) + [("default extraction", eg.extract(root))]:
        d = from_egglog_expr(t, shapes, coords)
        x = d.evaluate(vals)
        tree = sum(1 for _ in str(t).replace("(", " ( ").split() if _ not in "(),")  # rough tree size
        good = np.allclose(x, ref)
        ok_all &= good
        print(f"   [{'ok' if good else 'FAIL'}] {label:45s} nodes={d.metrics()['nodes']:3d}  "
              f"tile-level={d.is_tile_level()}")
    # sharing: substitution target mentions solve(L11,B1) twice; must be one node
    d = from_egglog_expr(targets["substitution"], shapes, coords)
    n_trsm_l11 = sum(1 for n in d.nodes if n.op == "TRSM" and d.nodes[n.inputs[0]].name == "L11")
    print(f"   sharing: TRSM(L11,B1) nodes in substitution DAG = {n_trsm_l11} (expect 1)")
    ok_all &= n_trsm_l11 == 1

    # ---------------- T3: random terms from the e-graph, lower, evaluate -----------
    print("\nT3 random DAG-consistent terms from the saturated e-graph -> export, lower, evaluate")
    for depth in (1, 2):
        root_e, shapes, coords, vals = inst(depth)
        eg, root = saturate(root_e)
        ref = from_egglog_expr(root_e, shapes, coords).evaluate(vals)
        n_ok, n_tile_before, flops_seen = 0, 0, set()
        N = 200
        for s in range(N):
            d = sample_dag(eg, shapes, coords, s)
            n_tile_before += d.is_tile_level()
            dl = lower(d)
            x = dl.evaluate(vals)
            n_ok += np.allclose(x, ref)
            flops_seen.add(round(dl.metrics()["flops"]))
        ok_all &= n_ok == N
        print(f"   depth {depth} ({2**depth}x{2**depth} tiles): {n_ok}/{N} correct after lowering; "
              f"{n_tile_before}/{N} were already tile-level; "
              f"{len(flops_seen)} distinct FLOP counts among samples (min {min(flops_seen)}, max {max(flops_seen)})")

    # ---------------- T4: mapping + simulation -------------------------------------
    print("\nT4 map + simulate on a mesh with data-locality enforcement (4x4 tiles, NRHS=1)")
    root_e, shapes, coords, vals = inst(2)
    eg, root = saturate(root_e)
    ref = from_egglog_expr(root_e, shapes, coords).evaluate(vals)
    # pick sampled terms with the smallest / largest FLOP count as the two extremes
    best, worst = None, None
    for s in range(200):
        d = lower(sample_dag(eg, shapes, coords, s))
        f = d.metrics()["flops"]
        if best is None or f < best[0]: best = (f, d)
        if worst is None or f > worst[0]: worst = (f, d)
    variants = {"min-FLOP sampled (substitution-like)": best[1],
                "max-FLOP sampled (inversion-heavy)": worst[1],
                "default extraction": lower(from_egglog_expr(eg.extract(root), shapes, coords))}
    hdr = f"   {'variant':38s} {'layout':10s} {'msgs':>5s} {'hop·msgs':>8s} {'words':>6s} {'flops':>6s} {'makespan':>9s} {'maxres':>6s} {'PEs':>4s}"
    print(hdr)
    for mesh in (Mesh(2, 2), Mesh(4, 4)):
        for lname, lay in (("2d-cyclic", layout_2d_cyclic(mesh)), ("1d-row", layout_1d_row(mesh))):
            for vname, d in variants.items():
                md = map_dag(d, mesh, lay)
                x = simulate(md, vals)
                good = np.allclose(x, ref)
                ok_all &= good
                m = md.metrics()
                print(f"   {vname:38s} {lname:10s} {m['messages']:5d} {m['hop_messages']:8d} {m['words']:6d} "
                      f"{m['flops']:6.0f} {m['makespan']:9.2f} {m['max_resident_tiles']:6d} {m['pes_used']:4d}"
                      f"  mesh={mesh.P}x{mesh.Q} {'ok' if good else 'FAIL'}")

    # ---------------- T5: negative tests --------------------------------------------
    print("\nT5 negative tests")
    mesh = Mesh(2, 2)
    md = map_dag(variants["default extraction"], mesh, layout_2d_cyclic(mesh))
    md.edges.pop()                      # delete one comm edge
    try:
        simulate(md, vals); print("   [FAIL] deleted edge not detected"); ok_all = False
    except LocalityError as e:
        print(f"   [ok] deleted edge detected: {str(e)[:70]}...")
    mesh_small = Mesh(2, 2, mem_tiles=3)
    md = map_dag(variants["default extraction"], mesh_small, layout_2d_cyclic(mesh_small))
    try:
        simulate(md, vals); print("   [FAIL] capacity overflow not detected"); ok_all = False
    except LocalityError as e:
        print(f"   [ok] capacity overflow detected: {e}")

    # ---------------- T6: scaling ---------------------------------------------------
    print("\nT6 scaling (default extraction, 2d-cyclic on 4x4 mesh)")
    for depth in (3, 4, 5):
        t0 = time.time()
        root_e, shapes, coords, vals = inst(depth)
        eg, root = saturate(root_e)
        t1 = time.time()
        d = lower(from_egglog_expr(eg.extract(root), shapes, coords))
        mesh = Mesh(4, 4)
        md = map_dag(d, mesh, layout_2d_cyclic(mesh))
        x = simulate(md, vals)
        ref = from_egglog_expr(root_e, shapes, coords).evaluate(vals)
        good = np.allclose(x, ref)
        ok_all &= good
        m = md.metrics(); dm = d.metrics()
        print(f"   {2**depth:2d}x{2**depth:<2d} tiles: saturate {t1-t0:5.1f}s | tile DAG nodes={dm['nodes']:5d} "
              f"{dm['by_op']} | msgs={m['messages']} words={m['words']} makespan={m['makespan']:.1f} "
              f"{'ok' if good else 'FAIL'}")

    print("\nALL OK" if ok_all else "\nSOME TESTS FAILED")


if __name__ == "__main__":
    main()
