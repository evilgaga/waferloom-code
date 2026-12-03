"""
agent/harness.py -- the ORACLE the coding agent writes against (2026-11-25).

The agent writes ONE python file (a "kernel plugin", see agent/kernels/_template.py) with three things:
    build_dag(nb, b)  -> blockdag.BlockDAG        the block equations (IR0 -> IR1 seed)
    KERNELS           -> {op name: ctor(shapes)}   tilegen scalar IR for every op the equations use
    reference(n, b)   -> (mats, want)             test matrices + the answer (numpy / LAPACK), independent of the above
Everything else (mapping, lowering, CSL) is the compiler's.  This script runs the plugin through the pipeline in
stages and writes a machine-readable report.json; each stage stops at the first failure with a STAGE CODE and the
raw error text, which is what the agent sees next.  Nothing in here is specific to any algorithm.

    python agent/harness.py agent/kernels/chol.py --grid 8x8 --n 64 --b 8 --out /tmp/h_chol [--place cyclic|blocked|both]
                                                  [--arch sim|hw] [--mode relay|multicast|segments] [--tol 1e-3]
stages (in order):
    load        import the plugin, check the three members exist
    vectorise   instantiate every kernel at (b x b), tilegen.vectorise + emit: syntax / aliasing / stream errors
    kernel_tests optional KERNEL_TESTS: each kernel's IR alone against the plugin's own small numpy case
    dag         build_dag: every op has a kernel, arity matches the kernel, block names are single tokens
    reference   plugin.reference(n, b): shapes, finite, want() defined for at least one block
    schedule    generic scheduler (owner computes, derived communication) for each placement; DFSchedule.verify
    numpy       execute the schedule at block level with the KERNEL IR (tilegen.interpret) and compare with want()
    package     fabric lowering + instruction tables + CSL (gen_lean.build) -> DIR/<place>/
    execute     instruction-level numpy executor on the emitted tables vs expected_store (check_package)
    cost        DAG cost model per placement (lean constants + calibration_v2); best placement = the "design"
exit code 0 iff every stage passed.  report.json: {"ok", "stage", "code", "error", "stages": {...}, "designs": [...]}
"""
import os, sys, json, argparse, importlib.util, traceback, time, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "compiler"))
import numpy as np


class StageError(Exception):
    def __init__(self, code, msg): super().__init__(msg); self.code = code


def _load(path):
    spec = importlib.util.spec_from_file_location("agent_kernel_plugin", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for name in ("build_dag", "KERNELS", "reference"):
        if not hasattr(m, name): raise StageError("missing_member", f"plugin has no `{name}` (needs build_dag(nb, b), KERNELS, reference(n, b))")
    if not isinstance(m.KERNELS, dict) or not m.KERNELS: raise StageError("missing_member", "KERNELS must be a non-empty dict {op name: ctor(shapes)}")
    return m


def _vectorise(m, b):
    import tilegen
    from compiler import localgen
    out = {}
    for name, ctor in m.KERNELS.items():
        # the ctor takes shapes=[(rows, cols)] per array; probe with 1..8 square shapes until it accepts
        last = None
        for nargs in range(1, 9):
            try: K = ctor([(b, b)] * nargs); break
            except Exception as e: last = e; K = None
        if K is None: raise StageError("kernel_ctor", f"kernel `{name}`: constructor failed for every arity 1..8 (last: {last!r})")
        if any("_" in a for a in K.args()): raise StageError("kernel_name", f"kernel `{name}`: array names must not contain '_' (got {K.args()})")
        K.base = name; K.shapes = [(b, b)] * len(K.args())
        tilegen._STRIDES = dict(tilegen._STRIDES, **tilegen.strides_of(K))
        try:
            body, rep = tilegen.vectorise(K)
        except Exception as e:
            raise StageError("vectorise", f"kernel `{name}` ({K.name}): {type(e).__name__}: {e}")
        try:
            d = localgen.Decls("var"); text, _ = tilegen.emit(K, tilegen.strides_of(K), d)
        except Exception as e:
            raise StageError("emit", f"kernel `{name}` ({K.name}): CSL emission failed: {type(e).__name__}: {e}")
        c = tilegen.cost(K)
        out[name] = {"instance": K.name, "args": K.args(), "nargs": len(K.args()), "vector": c["vector"], "scalar": c["scalar"],
                     "interchanged": c["interchanged"], "model_cycles": round(c["cycles"]), "streams": sorted(getattr(K, "streams", {}))}
    return out


def _kernel_tests(m, b, tol):
    """optional plugin member KERNEL_TESTS = {op: fn(b) -> (arrays: {name: ndarray in kernel arg order}, expected: {name: ndarray})}
    -- runs each kernel's IR alone on the plugin's own test and compares, so a wrong tile kernel is reported by name
    instead of as a wrong block somewhere in the DAG."""
    import tilegen
    tests = getattr(m, "KERNEL_TESTS", {}) or {}
    out = {}
    for name, fn in tests.items():
        if name not in m.KERNELS: raise StageError("kernel_test", f"KERNEL_TESTS has `{name}` but KERNELS does not")
        arrays, expected = fn(b)
        K = m.KERNELS[name]([np.asarray(v).shape for v in arrays.values()]); K.base = name; K.shapes = [np.asarray(v).shape for v in arrays.values()]
        if list(arrays) != K.args(): raise StageError("kernel_test", f"`{name}` test arrays {list(arrays)} must be in the kernel's argument order {K.args()}")
        work = {k: np.array(v, np.float32) for k, v in arrays.items()}
        try: tilegen.interpret(K, work)
        except Exception as e: raise StageError("kernel_test", f"`{name}` IR interpretation raised {type(e).__name__}: {e}")
        for k, want in expected.items():
            err = float(np.abs(work[k] - np.asarray(want, np.float32)).max())
            if not np.isfinite(err) or err > tol: raise StageError("kernel_wrong", f"kernel `{name}` alone: array {k} max abs error {err:.3e} > tol {tol:g} on the plugin's KERNEL_TESTS case")
            out.setdefault(name, {})[k] = err
    return out


def _dag(m, nb, b, kinfo):
    try: g = m.build_dag(nb, b)
    except Exception as e: raise StageError("build_dag", f"build_dag({nb}, {b}) raised {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
    if not g.ops: raise StageError("empty_dag", "build_dag produced no ops")
    for o in g.ops:
        if o.name not in kinfo: raise StageError("op_without_kernel", f"op #{o.idx} `{o.name}` has no entry in KERNELS (kernels: {sorted(kinfo)})")
        blks = list(o.outs) + [x for x in o.ins if x not in o.outs]
        if len(blks) != kinfo[o.name]["nargs"]:
            raise StageError("arity", f"op #{o.idx} `{o.name}` touches {len(blks)} distinct blocks {blks} but its kernel takes {kinfo[o.name]['nargs']} arrays {kinfo[o.name]['args']} (outputs first, then inputs not already outputs)")
        for x in blks:
            if not (isinstance(x, tuple) and len(x) == 3 and isinstance(x[0], str) and "_" not in x[0]):
                raise StageError("block_name", f"op #{o.idx} `{o.name}`: block {x!r} must be ('Name', i, j) with a '_'-free name")
    inputs = sorted(g.inputs); names = sorted({x[0] for o in g.ops for x in o.ins + o.outs})
    return g, {"ops": len(g.ops), "op_names": sorted({o.name for o in g.ops}), "inputs": len(inputs), "arrays": names,
               "flops": sum(o.flops for o in g.ops)}


def _reference(m, n, b, g):
    try: mats, want = m.reference(n, b)
    except Exception as e: raise StageError("reference", f"reference({n}, {b}) raised {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
    nb = n // b
    for blk in g.inputs:
        if blk[0] not in mats: raise StageError("reference_input", f"input block {blk} but reference() gave no matrix for '{blk[0]}' (mats keys {sorted(mats)})")
        try: a = np.asarray(mats[blk[0]](blk[1], blk[2]), np.float32)
        except Exception as e: raise StageError("reference_input", f"mats['{blk[0]}']({blk[1]},{blk[2]}) raised {e!r}")
        if a.shape != (b, b): raise StageError("reference_shape", f"mats['{blk[0]}']({blk[1]},{blk[2]}) has shape {a.shape}, expected ({b},{b})")
        if not np.isfinite(a).all(): raise StageError("reference_nan", f"input block {blk} contains nan/inf")
    outs = {x for o in g.ops for x in o.outs}
    wanted = [x for x in outs if want(x) is not None]
    if not wanted: raise StageError("reference_want", "want(blk) is None for every output block -- nothing would be checked")
    for x in wanted:
        a = np.asarray(want(x), np.float32)
        if a.shape != (b, b): raise StageError("reference_shape", f"want({x}) has shape {a.shape}, expected ({b},{b})")
    return mats, want, {"checked_blocks": len(wanted), "inputs": len(g.inputs)}


def _schedule(g, h, w, b, place_name, m, nb):
    import dataflow as DF, blockdag as BD, tilegen
    place = DF.cyclic_home(h, w) if place_name == "cyclic" else DF.blocked_home(h, w, nb)
    try: S = BD.schedule(g, h, w, place, b, name=f"{getattr(m, 'NAME', 'agent')} generic {place_name} n={nb*b} b={b}")
    except Exception as e: raise StageError("schedule", f"generic scheduler failed ({place_name}): {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
    ok, msg = S.verify()
    if not ok: raise StageError("verify", f"DFSchedule.verify ({place_name}): {msg}")
    saved = {k: tilegen.LIBRARY.get(k) for k in m.KERNELS}
    tilegen.LIBRARY.update(m.KERNELS)
    BD.tiles_for(S, list(m.KERNELS), b)
    S._agent_saved_library = saved
    return S, {"steps": len(S.steps), "multicasts": BD.comm_volume(S)[0], "dest_words": BD.comm_volume(S)[1]}


def _numpy(S, mats, want, tol):
    import make_initial_store as MIS
    try: val = MIS.run_numpy(S, mats)
    except Exception as e: raise StageError("numpy_exec", f"block-level execution with the kernel IR raised {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
    errs = {}
    for blk, v in val.items():
        wv = want(blk)
        if wv is None: continue
        if not np.isfinite(v).all(): raise StageError("numpy_nan", f"block {blk} is nan/inf after execution")
        errs[blk] = float(np.abs(v - np.asarray(wv, np.float32)).max())
    worst = max(errs.values()); wb = max(errs, key=errs.get)
    if worst > tol:
        bad = sorted(errs.items(), key=lambda kv: -kv[1])[:5]
        raise StageError("wrong_result", f"max abs error {worst:.3e} > tol {tol:g}; worst blocks: " + ", ".join(f"{k}: {v:.2e}" for k, v in bad))
    return {"max_abs_err": worst, "worst_block": list(wb), "blocks_checked": len(errs)}


def _package(S, mats, want, out, arch, mode, n, b, m):
    import gen_lean, make_initial_store as MIS
    os.makedirs(out, exist_ok=True)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            gen_lean.build(S, out, arch, getattr(m, "NAME", "agent"), n, mode=mode,
                           extra=lambda o, tables, stores, info: MIS.write_stores(S, mats, want, o, b, getattr(m, "NAME", "agent")))
    except AssertionError as e:
        raise StageError("lowering", f"fabric lowering/validation failed ({mode}): {e}\n{buf.getvalue()[-1500:]}")
    except Exception as e:
        raise StageError("package", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}\n{buf.getvalue()[-1500:]}")
    model = json.load(open(f"{out}/model.json")) if os.path.exists(f"{out}/model.json") else {}
    return {"dir": out, "model": {k: model[k] for k in model if isinstance(model[k], (int, float))}, "log_tail": buf.getvalue()[-600:]}


def _execute(out, h, w, mode, m):
    import check_package as CP, tilegen
    tilegen.LIBRARY.update(m.KERNELS)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf): err = CP.check(out, h, w)
    except Exception as e: raise StageError("execute", f"instruction-level executor raised {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
    if err > 1e-2: raise StageError("execute_mismatch", f"emitted instruction tables disagree with expected_store: max abs err {err:.3e}")
    return {"max_abs_err": err}


def _cost(S):
    import cost_dag as CD
    lean = CD.simulate(S, 10, 1, 30, relay=False, HOP_PT=5, contention=True)
    v2 = CD.simulate(S, 5, 0.5, 5, relay=False, HOP_PT=1, contention=True, SEG=40)
    return {"dag_lean": round(lean), "dag_calib2": round(v2), "steps": len(S.steps)}


def run(a):
    h, w = map(int, a.grid.split("x")); nb = a.n // a.b
    rep = {"ok": False, "stage": None, "code": None, "error": None, "stages": {}, "designs": [], "args": vars(a), "time": {}}
    t0 = time.time()
    def stage(name, fn):
        t = time.time()
        try: r = fn()
        except StageError as e:
            rep["stage"], rep["code"], rep["error"] = name, e.code, str(e); raise
        except Exception as e:
            rep["stage"], rep["code"], rep["error"] = name, "internal", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"; raise StageError("internal", str(e))
        finally: rep["time"][name] = round(time.time() - t, 2)
        return r
    try:
        m = stage("load", lambda: _load(a.plugin))
        kinfo = stage("vectorise", lambda: _vectorise(m, a.b)); rep["stages"]["vectorise"] = kinfo
        rep["stages"]["kernel_tests"] = stage("kernel_tests", lambda: _kernel_tests(m, a.b, a.tol))
        g, dinfo = stage("dag", lambda: _dag(m, nb, a.b, kinfo)); rep["stages"]["dag"] = dinfo
        mats, want, rinfo = stage("reference", lambda: _reference(m, a.n, a.b, g)); rep["stages"]["reference"] = rinfo
        places = ["cyclic", "blocked"] if a.place == "both" else [a.place]
        for pl in places:
            S, sinfo = stage(f"schedule[{pl}]", lambda: _schedule(g, h, w, a.b, pl, m, nb)); d = {"place": pl, **sinfo}
            d["numpy"] = stage(f"numpy[{pl}]", lambda: _numpy(S, mats, want, a.tol))
            d["cost"] = stage(f"cost[{pl}]", lambda: _cost(S))
            if not a.no_package:
                out = os.path.join(a.out, pl)
                d["package"] = stage(f"package[{pl}]", lambda: _package(S, mats, want, out, a.arch, a.mode, a.n, a.b, m))
                d["execute"] = stage(f"execute[{pl}]", lambda: _execute(out, h, w, a.mode, m))
            rep["designs"].append(d)
        best = min(rep["designs"], key=lambda d: d["cost"]["dag_calib2"])
        rep["best"] = {"place": best["place"], "dag_calib2": best["cost"]["dag_calib2"], "dag_lean": best["cost"]["dag_lean"], "steps": best["steps"]}
        rep["ok"] = True
    except StageError:
        pass
    rep["time"]["total"] = round(time.time() - t0, 2)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1, default=str)
    if rep["ok"]:
        print(f"OK  {a.plugin}: " + "; ".join(f"{d['place']} steps {d['steps']} multicasts {d['multicasts']} err {d['numpy']['max_abs_err']:.1e} model {d['cost']['dag_calib2']}" for d in rep["designs"]))
    else:
        print(f"FAIL {a.plugin} at stage {rep['stage']} [{rep['code']}]:\n{rep['error']}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plugin"); p.add_argument("--grid", default="8x8"); p.add_argument("--n", type=int, default=64); p.add_argument("--b", type=int, default=8)
    p.add_argument("--place", default="both", choices=["cyclic", "blocked", "both"]); p.add_argument("--arch", default="sim", choices=["sim", "hw"])
    p.add_argument("--mode", default="segments", choices=["relay", "multicast", "segments"]); p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--out", required=True); p.add_argument("--no-package", action="store_true", help="stop after the block-level numpy check + cost (fast inner loop)")
    sys.exit(run(p.parse_args()))
