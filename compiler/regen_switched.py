import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys, os; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import fabric as F, dataflow as DF, expand_df, emit_interp
import make_initial_store as MIS
ROOT = os.environ.get("OUTROOT", _HERE); ARCH = os.environ.get("ARCH", "wse3-hw")
F.ARCH = "wse3-hw"; F.POSITIONS_PER_COLOR = 4; DF.LITE = False
for kind, S, out, title in (("trsm", DF.trsm_2d(8, 8, 64, 64, 8), "out_trsm_8x8_switched", "dataflow TRSM 8x8, switched multicast"),
                            ("chol", DF.chol_2d(8, 8, 64, 8), "out_chol_8x8_switched", "dataflow Cholesky 8x8, switched multicast")):
    ex = expand_df.expand_dataflow_switched(S); ok, res, f = expand_df.validate_switched(ex, verbose=False); assert ok
    emit_interp.STORE_MAPS = {}
    tables, stores, qmaps = emit_interp.program_df(ex, f.color_of, 8)
    emit_interp.emit(8, 8, f, tables, stores, qmaps, f"{ROOT}/{out}", title, arch=ARCH); MIS.make(kind, 8, 8, 64, 8, f"{ROOT}/{out}")
print("switched outputs written to", ROOT)
