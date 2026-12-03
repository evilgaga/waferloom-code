import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""E6: 2.5D Cholesky outputs (relay for the simulator tree, switched for the hardware tree), with the
numpy end-to-end check through the interpreter tables."""
import sys, os, json; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, dataflow as DF, schedule_v4 as S4, expand_df, emit_interp, interp_numpy
import make_initial_store as MIS
ROOT = os.environ.get("OUTROOT", _HERE); ARCH = os.environ.get("ARCH", "wse3-sim-1.4")
DF.LITE = False
def finish(kind, S, outdir, f, tables, stores, qmaps, info, layers):
    MIS.make(kind, 8, 8, 64, 8, outdir, layers=layers)
    r = S.cost(S4.HW(gamma=1.5)); ra = S.cost_async(S4.HW(gamma=1.5))
    json.dump({"predicted_cycles": r["cost"], "predicted_async": ra["cost"], "note": "dataflow cost (sync / async) without per-hop control overhead"}, open(f"{outdir}/model.json", "w"))
    init = {k: np.array(v, np.float32) for k, v in json.load(open(f"{outdir}/initial_store.json")).items()}
    store = interp_numpy.run(outdir, 8, 8, f, init)
    expect = json.load(open(f"{outdir}/expected_store.json"))
    err = max(float(np.abs(store[tuple(map(int, k.split(",")))][off:off + len(vals)] - np.array(vals, np.float32)).max()) for k, blocks in expect.items() for name, (off, vals) in blocks.items())
    print(f"{outdir.split('/')[-1]}: colors={info['colors']} prog={info['maxlen']} store={info['maxstore']} numpy-interpreter vs LAPACK {err:.2e}  model sync {r['cost']:.0f} async {ra['cost']:.0f}")
S = DF.chol_25d(8, 8, 64, 8, 2, 2)
assert S.verify()[0]
if ARCH == "wse3-hw":
    F.ARCH = "wse3-hw"; F.POSITIONS_PER_COLOR = 4
    ex = expand_df.expand_dataflow_switched(S); ok, res, f = expand_df.validate_switched(ex, verbose=False); assert ok
    emit_interp.STORE_MAPS = {}; tables, stores, qmaps = emit_interp.program_df(ex, f.color_of, 8)
    out = f"{ROOT}/out_chol25_8x8_switched"; info = emit_interp.emit(8, 8, f, tables, stores, qmaps, out, "2.5D Cholesky 8x8 n=64 b=8 c=2x2, switched multicast", arch=ARCH)
    finish("chol25", S, out, f, tables, stores, qmaps, info, (2, 2))
else:
    F.ARCH = "wse3-sim-1.4"; F.POSITIONS_PER_COLOR = 1
    ex = expand_df.expand_dataflow(S); ok, res, color_of = expand_df.validate(ex, verbose=False); assert ok
    f = F.Fabric(8, 8); f.allocate([ex.streams], auto_split=False)
    emit_interp.STORE_MAPS = {}; tables, stores, qmaps = emit_interp.program_df(ex, color_of, 8)
    out = f"{ROOT}/out_chol25_8x8"; info = emit_interp.emit(8, 8, f, tables, stores, qmaps, out, "2.5D Cholesky 8x8 n=64 b=8 c=2x2, relay", arch=ARCH)
    finish("chol25", S, out, f, tables, stores, qmaps, info, (2, 2))
