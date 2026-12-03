import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Column 3 at 8x8: the searched schedule (3D c=2x2 local layers, interleaved), f32, n = 64 and 128."""
import sys, os, json; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, schedule_v4 as S4, emit_interp, interp_numpy
from ir_point import IRPoint; from expand3d import expand_3d_local
import make_initial_store_3d as M3
ROOT = "/mnt/user-data/outputs/gemm_3col"
for n in (64, 128):
  for dtype in ("f32", "f16"):
    for arch, tree in (("wse3-sim-1.4", "sim"), ("wse3-hw", "hw")):
        F.POSITIONS_PER_COLOR = 1
        pt = IRPoint("3d", 8, 8, {"c_r": 2, "c_c": 2, "layout": "interleaved", "m": n, "k": n, "n": n, "inlayer": "local"})
        ex3 = expand_3d_local(pt); comm = [p for p in ex3.phases if p.streams]
        f3 = F.Fabric(8, 8); res3 = f3.allocate([ph.bundles for ph in comm], auto_split=False); assert res3["ok"]
        color_of3 = {nm: c.cid for c in f3.colors for names in c.names for nm in names}
        emit_interp.STORE_MAPS = {}
        tables, stores, qmaps = emit_interp.program_3d(ex3, color_of3)
        out = f"{ROOT}/{tree}/col3_3d_c4_8x8_{n}_{dtype}"
        info = emit_interp.emit(8, 8, f3, tables, stores, qmaps, out, f"3D local layers c=2x2 interleaved, 8x8, {n}^3 {dtype}", arch=arch, dtype=dtype)
        M3.make(8, 8, 2, 2, "interleaved", n, n, n, out)
        hw = S4.HW(tile_gamma=True, step_overhead=700)
        r = S4.analytic_3d_cost(8, 8, 2, 2, "local", n, n, n, hw, layout="interleaved")
        json.dump({"predicted_cycles": r["cost"]}, open(f"{out}/model.json", "w"))
        if arch == "wse3-hw": open(f"{out}/HW_DIALECT", "w").write("")
        init = {k: np.array(v, np.float32) for k, v in json.load(open(f"{out}/initial_store.json")).items()}
        store = interp_numpy.run(out, 8, 8, f3, init); expect = json.load(open(f"{out}/expected_store.json"))
        err = max(float(np.abs(store[tuple(map(int, k.split(",")))][off:off + len(vals)] - np.array(vals, np.float32)).max()) for k, blocks in expect.items() for name, (off, vals) in blocks.items())
        print(f"{out}: colors={info['colors']} store={info['maxstore']} numpy {err:.2e} model {r['cost']:,.0f}")
