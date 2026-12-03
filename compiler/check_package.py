import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Instruction-level check of a generated package: run its prog.json tables in the numpy executor with its
initial_store.json and compare with expected_store.json (the same comparison run.py does on the machine)."""
import sys, json, os; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, interp_numpy

def check(outdir, h, w, trace=None, **dims):
    """trace: (S, mats) -- also run the block-level reference with write tracing and compare the executor's writes
    one by one (interp_numpy.TRACE); the first divergences (PE, pc, op, block, k-th write, err) are printed, which
    localises a wrong result to the instruction that produced it instead of to the final store."""
    for k, v in dims.items(): setattr(interp_numpy, k, v)
    if trace is not None:
        import make_initial_store as MIS
        S, mats = trace; tr = {}; MIS.run_numpy(S, mats, trace=tr); interp_numpy.TRACE = (tr, 1e-3)
    else: interp_numpy.TRACE = None
    f = F.Fabric(h, w)
    if os.path.exists(f"{outdir}/positions.json"):
        # switched / ring package: a stand-in SwitchFabric with the emitted positions; interp_numpy advances them on op 7
        class _C:
            def __init__(self, cid): self.cid = cid; self.positions = {}
        class _SF:
            position_at = {}
        F.RING_SWITCH = True                # WSE-3: the 4 positions form a ring (hardware probe 2026-11-06); interp_numpy reads this flag
        f = _SF(); cols = {}
        for k, pos in json.load(open(f"{outdir}/positions.json")).items():
            y, x, cid = map(int, k.split(",")); cols.setdefault(cid, _C(cid)).positions[(y, x)] = [(frozenset(rx), frozenset(tx)) for rx, tx in pos]
        f.colors = [cols[c] for c in sorted(cols)]
    else:
        routes = json.load(open(f"{outdir}/routes.json"))
        tbl = {((int(k.split(",")[0]), int(k.split(",")[1])), int(k.split(",")[2])): (frozenset(v[0]), frozenset(v[1])) for k, v in routes.items()}
        interp_numpy.fabsim.route_table = lambda f_, position=None: tbl
    if os.path.exists(f"{outdir}/stmt_kernels.json"):
        import kernelgen
        if os.path.exists(f"{outdir}/format_plugin.py"): kernelgen.load_plugin(f"{outdir}/format_plugin.py")
        interp_numpy.STMT_KERNELS = [kernelgen.Spec.from_json(d) for d in json.load(open(f"{outdir}/stmt_kernels.json"))]
    if os.path.exists(f"{outdir}/tiles.json"):
        import tilegen
        interp_numpy.TILES = [tilegen.instance(n, sh) for n, sh in json.load(open(f"{outdir}/tiles.json"))]
    init = {k: np.array(v, np.float32) for k, v in json.load(open(f"{outdir}/initial_store.json")).items()}
    expect = json.load(open(f"{outdir}/expected_store.json"))
    try:
        store = interp_numpy.run(outdir, h, w, f, init)
    finally:
        if interp_numpy.TRACE is not None and interp_numpy.TRACE_LOG:
            print(f"  TRACE: {len(interp_numpy.TRACE_LOG)} divergent writes (PE, pc, op, block, k-th write, err):")
            for t in interp_numpy.TRACE_LOG[:5]: print("    ", t)
        interp_numpy.TRACE = None
    err = 0.0
    for key, blocks in expect.items():
        pe = tuple(map(int, key.split(",")))
        for name, (off, vals) in blocks.items():
            want = np.array([np.nan if v is None else v for v in vals], np.float32); m = ~np.isnan(want)
            got = store[pe][off:off + len(vals)][m]
            # NaN-proof (review 2026-11-28): max(0.0, nan) is 0.0, so a NaN store used to pass; a non-finite word is a failure
            err = max(err, float(np.abs(got - want[m]).max()) if (got.shape == want[m].shape and np.all(np.isfinite(got))) else float("inf"))
    print(f"{outdir}: instruction-level numpy executor vs expected_store: max abs err {err:.2e}")
    return err

if __name__ == "__main__":
    h, w = map(int, sys.argv[2].split("x")); check(sys.argv[1], h, w)
