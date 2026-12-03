import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Emit a GEMV with a given column-reduction tree (reduce_tree.Node) through the GENERIC path:
   gemv_tree -> expand_dataflow_segments (static pass-through routes) -> emit_df_unrolled (lean carrier)
and check it with the numpy executor.  No tree-specific emitter."""
import sys, os, json; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, dataflow as DF, reduce_tree as RT, expand_df, emit_interp, emit_df_unrolled, interp_numpy
DF.LITE = False

def build(P, n, tree, dtype, arch, out, title=None):
    F.ARCH = "wse3-sim-1.4"; F.POSITIONS_PER_COLOR = 1
    S = RT.gemv_tree(P, P, n, n, tree); ok, why = S.verify(); assert ok, why
    Mt, Nt, root = S.gemv                       # Nt = words per segment; root = holder, or the tuple of holders of a SplitTree
    k = len(root) if isinstance(root, tuple) else 1; roots = root if k > 1 else (root,)
    ex = expand_df.expand_dataflow_segments(S); ok, res, color_of = expand_df.validate(ex, verbose=False); assert ok, res
    qok, qinfo = expand_df.segment_queue_check(ex, color_of); assert qok, qinfo
    f = F.Fabric(P, P); f.allocate([ex.streams], auto_split=False)
    emit_interp.STORE_MAPS = {}; tables, stores, qmaps = emit_interp.program_df(ex, color_of, 1)
    os.makedirs(out, exist_ok=True)
    info = emit_df_unrolled.emit(P, P, f, tables, stores, qmaps, out, title or f"GEMV tree {tree.bracketing()} {P}x{P} M=N={n} {dtype} LEAN", arch=arch, matvec_dims=(Mt, Nt), dtype=dtype)
    rng = np.random.default_rng(0); x = rng.standard_normal(n).astype(np.float32); W = rng.standard_normal((n, n)).astype(np.float32)
    init, expect = {}, {}
    for pe, smap in emit_interp.STORE_MAPS.items():
        key = f"{pe[0]},{pe[1]}"; arr = np.zeros(info["maxstore"], np.float32)
        for name, (off, ln) in smap.items():
            parts = name.split("_"); kind = parts[0][0]; s = int(parts[0][1:]) if len(parts[0]) > 1 else 0   # W1_py_px = segment 1
            py, px = int(parts[1]), int(parts[2]); c0 = px * Nt * k + s * Nt                                  # column offset of the segment
            if kind == "W": arr[off:off + ln] = W[py * Mt:(py + 1) * Mt, c0:c0 + Nt].ravel()
            elif kind == "x": arr[off:off + ln] = x[py * Mt:(py + 1) * Mt]
            if kind == "y" and pe == (roots[s], px) and py == roots[s]:
                expect.setdefault(key, {})[name] = [off, (x @ W)[c0:c0 + Nt].tolist()]
        init[key] = arr.tolist()
    json.dump(init, open(f"{out}/initial_store.json", "w")); json.dump(expect, open(f"{out}/expected_store.json", "w"))
    json.dump({"tree": tree.bracketing(), "stats": tree.stats(), "colors": res["colors"], "queues": qinfo, "steps": len(S.steps)}, open(f"{out}/model.json", "w"), indent=1)
    if arch == "wse3-hw": open(f"{out}/HW_DIALECT", "w").write("")
    interp_numpy.MATVEC_DIMS = (Mt, Nt)
    store = interp_numpy.run(out, P, P, f, {k: np.array(v, np.float32) for k, v in init.items()})
    err = max(float(np.abs(store[tuple(map(int, k.split(",")))][off:off + len(vals)] - np.array(vals, np.float32)).max()) for k, blocks in expect.items() for name, (off, vals) in blocks.items())
    print(f"{out}: colors={res['colors']} queues={qinfo} classes={info['classes']} prog={info['maxlen']} numpy vs x@W {err:.2e}")
    return err

if __name__ == "__main__":
    for name, t in (("kary3", RT.kary(0, 7, 3)), ("twolevel2", RT.twolevel(8, 2)), ("chain", RT.chain(0, 7, 4))):
        build(8, 64, t, "f32", "wse3-sim-1.4", f"{_ROOT}/experiments/gemv_tree/sim/{name}_8x8_64_f32")


def from_json(d):
    if not d["children"]: return RT.leaf(d["holder"])
    ch = [from_json(c) for c in d["children"]]
    return RT.node(ch, [c.holder for c in ch].index(d["holder"]))


def emit_searched(P, n, key_prefix, tag):
    """emit the tree the search picked (experiments/gemv_tree_search.json) + the named references, both dialects"""
    res = json.load(open(f"{_ROOT}/experiments/gemv_tree_search.json"))["results"]
    key = next(k for k in res if k.startswith(key_prefix))
    best = from_json(res[key]["tree"])
    trees = {"searched": best, "twolevel2": RT.twolevel(P, 2), "binary": RT.binary(0, P - 1, "left"), "kary3": RT.kary(0, P - 1, 3)}
    for dtype in ("f16", "f32"):
        for arch, tree_dir in (("wse3-sim-1.4", "sim"), ("wse3-hw", "hw")):
            for name, t in trees.items():
                if name != "searched" and P > 16: continue
                out = f"{_ROOT}/experiments/gemv_tree/{tree_dir}/col3_gemv_tree_{name}_{P}x{P}_{n}_{dtype}"
                try: build(P, n, t, dtype, arch, out, title=f"GEMV {tag} tree={name} {t.bracketing() if P <= 16 else ''} {P}x{P} M=N={n} {dtype} LEAN segments")
                except AssertionError as e: print(out, "INFEASIBLE", str(e)[:80])
