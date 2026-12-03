import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys, os, json; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, dataflow as DF, expand_df, emit_interp, interp_numpy
import make_initial_store as MIS
ROOT = os.environ.get("OUTROOT", _HERE + "/hw"); ARCH = "wse3-hw"
DF.LITE = False; F.ARCH = "wse3-sim-1.4"; F.POSITIONS_PER_COLOR = 1
for kind, S, out, layers in (("chol", DF.chol_2d(8, 8, 64, 8), "out_chol_8x8_multicast", (1, 1)),
                             ("chol25", DF.chol_25d(8, 8, 64, 8, 2, 2), "out_chol25_8x8_n64_multicast", (2, 2)),
                             ("chol25", DF.chol_25d(8, 8, 128, 8, 2, 2), "out_chol25_8x8_n128_multicast", (2, 2)),
                             ("chol", DF.chol_2d(8, 8, 128, 8), "out_chol_8x8_n128_multicast", (1, 1))):
    ex = expand_df.expand_dataflow_multicast(S); ok, res, color_of = expand_df.validate_multicast(ex, verbose=False); assert ok, res
    f = F.Fabric(8, 8); f.allocate([ex.streams], auto_split=False)
    emit_interp.STORE_MAPS = {}; tables, stores, qmaps = emit_interp.program_df(ex, color_of, 8)
    d = f"{ROOT}/{out}"; info = emit_interp.emit(8, 8, f, tables, stores, qmaps, d, f"{kind} 8x8 multicast (rebind)", arch=ARCH)
    MIS.make(kind, 8, 8, 64 if "n128" not in out else 128, 8, d, layers=layers); open(d + "/HW_DIALECT", "w").write("")
    init = {k: np.array(v, np.float32) for k, v in json.load(open(d + "/initial_store.json")).items()}
    store = interp_numpy.run(d, 8, 8, f, init); expect = json.load(open(d + "/expected_store.json"))
    err = max(float(np.abs(store[tuple(map(int, k.split(",")))][off:off + len(vals)] - np.array(vals, np.float32)).max()) for k, blocks in expect.items() for name, (off, vals) in blocks.items())
    print(f"{out}: colors={info['colors']} prog={info['maxlen']} store={info['maxstore']} rebinds={sum(1 for t in tables.values() for r in t if r[0] == 13)} numpy vs LAPACK {err:.2e}")
