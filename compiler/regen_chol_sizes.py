import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys, os, json; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, dataflow as DF, schedule_v4 as S4, expand_df, emit_interp, interp_numpy
import make_initial_store as MIS
ROOT = os.environ.get("OUTROOT", _HERE); ARCH = os.environ.get("ARCH", "wse3-sim-1.4")
DF.LITE = False; F.ARCH = "wse3-sim-1.4"; F.POSITIONS_PER_COLOR = 1
for n in (64, 128, 192):
    for kind, S, out, layers in (("chol", DF.chol_2d(8, 8, n, 8), f"out_chol_8x8_n{n}", (1, 1)), ("chol25", DF.chol_25d(8, 8, n, 8, 2, 2), f"out_chol25_8x8_n{n}", (2, 2))):
        assert S.verify()[0]
        ex = expand_df.expand_dataflow(S); ok, res, color_of = expand_df.validate(ex, verbose=False); assert ok
        f = F.Fabric(8, 8); f.allocate([ex.streams], auto_split=False)
        emit_interp.STORE_MAPS = {}; tables, stores, qmaps = emit_interp.program_df(ex, color_of, 8)
        d = f"{ROOT}/{out}"; info = emit_interp.emit(8, 8, f, tables, stores, qmaps, d, f"{kind} 8x8 n={n} b=8 relay", arch=ARCH)
        MIS.make(kind, 8, 8, n, 8, d, layers=layers)
        if ARCH == "wse3-hw": open(d + "/HW_DIALECT", "w").write("")
        init = {k: np.array(v, np.float32) for k, v in json.load(open(d + "/initial_store.json")).items()}
        store = interp_numpy.run(d, 8, 8, f, init); expect = json.load(open(d + "/expected_store.json"))
        err = max(float(np.abs(store[tuple(map(int, k.split(",")))][off:off + len(vals)] - np.array(vals, np.float32)).max()) for k, blocks in expect.items() for name, (off, vals) in blocks.items())
        print(f"{out} [{ARCH}]: colors={info['colors']} prog={info['maxlen']} store={info['maxstore']} numpy vs LAPACK {err:.2e}")
