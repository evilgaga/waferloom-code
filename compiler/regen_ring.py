"""Ring-switch packages (docs/color_ring_design.md): full-line flood streams, colours time-multiplexed on the WSE-3
4-position ring (3 colours for block-cyclic Cholesky vs 17 static segments).  A/B partner: regen_switched.py
(out_chol_8x8_switched, the silicon-validated switched lowering).  Executor check in-process (ring semantics)."""
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
import sys, os, json; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, dataflow as DF, expand_df, emit_interp, interp_numpy
import make_initial_store as MIS
ROOT = os.environ.get("OUTROOT", f"{_ROOT}/experiments/batch2/hw"); ARCH = os.environ.get("ARCH", "wse3-hw")
F.set_arch("wse3-hw"); DF.LITE = False
jobs = [("chol", DF.chol_2d(8, 8, 64, 8), "chol_8x8_64_ring", 64), ("chol", DF.chol_2d(8, 8, 128, 8), "chol_8x8_128_ring", 128),
      ("trsm", DF.trsm_2d(8, 8, 64, 64, 8), "trsm_8x8_64_ring", 64)]
def build(kind, S, out, n, mode):
    """mode ring: full-line floods on ring-switched colours; seg: the pass-through segments lowering (static colours,
    dynamic queue pool) through the SAME interpreter carrier -- the A/B partner"""
    if mode == "ring":
      ex = expand_df.expand_dataflow_ring(S); ok, res, f = expand_df.validate_ring(ex, verbose=True); assert ok, res
      color_of = f.color_of; title = f"dataflow {kind} 8x8 n={n}, ring-switch lowering ({res['colors']} colours)"
    else:
      ex = expand_df.expand_dataflow_segments(S, dynamic_queues=True); ok, res, color_of = expand_df.validate(ex, verbose=False); assert ok, res
      qok, qinfo = expand_df.segment_queue_check(ex, color_of); assert qok, qinfo
      f = F.Fabric(S.h, S.w); f.allocate([ex.streams], auto_split=False); title = f"dataflow {kind} 8x8 n={n}, segments lowering ({res['colors']} colours)"
      res = dict(res); res.setdefault("row_colors", -1); res.setdefault("col_colors", -1); res.setdefault("max_queues", -1)
    emit_interp.STORE_MAPS = {}
    tables, stores, qmaps = emit_interp.program_df(ex, color_of, 8)
    d = f"{ROOT}/{out}"
    emit_interp.emit(8, 8, f, tables, stores, qmaps, d, title, arch=ARCH)
    MIS.make(kind, 8, 8, n, 8, d)
    return ex, res, f, tables, stores, d

if os.environ.get("QUICK"): jobs = jobs[:1]          # regress: chol n=64 ring + seg only
for kind, S, out, n in jobs:
  for mode in ("ring", "seg"):
    if mode == "seg": out = out.replace("_ring", "_seg")
    ex, res, f, tables, stores, d = build(kind, S, out, n, mode)
    store = interp_numpy.run(d, 8, 8, f, {k: np.array(v, np.float32) for k, v in json.load(open(f"{d}/initial_store.json")).items()})
    expect = json.load(open(f"{d}/expected_store.json")); err = 0.0
    for key, blocks in expect.items():
      y, x = map(int, key.split(","))
      for name, (off, vals) in blocks.items():
          err = max(err, float(np.abs(store[(y, x)][off:off + len(vals)] - np.array(vals, np.float32)).max()))
    print(f"{out}: colours {res['colors']} (row {res['row_colors']}, col {res['col_colors']}), max queues/PE/phase {res['max_queues']}, prog {max(len(t) for t in tables.values())}, store {max(stores.values())}, executor max abs err {err:.2e}")
    json.dump({"mode": mode, "colors": res["colors"], "row_colors": res["row_colors"], "col_colors": res["col_colors"], "max_queues": res["max_queues"], "executor_err": err}, open(f"{d}/lowering.json", "w"))
