import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Regenerate all four outputs for WSE-3 and run the physical end-to-end checks."""
import sys, os, json
sys.path.insert(0, _HERE); sys.path.insert(0, _ROOT)
import numpy as np
import fabric as F, dataflow as DF, schedule_v4 as S4
F.POSITIONS_PER_COLOR = 1
from ir_point import IRPoint
from expand import expand
from route import allocate, check
from reference import run_reference, initial_tiles, execute_physical
import emit_csl, emit_interp, expand_df, interp_numpy
from expand3d import expand_3d_local, layer_members
import make_initial_store as MIS

import os
ROOT = os.environ.get("OUTROOT", _HERE)
ARCH = os.environ.get("ARCH", "wse3-sim-1.4")

# ---------------- MeshGEMM
pt = IRPoint("circulation", 8, 8, {"m": 64, "k": 64, "n": 64, "placement": "interleave"})
ex = expand(pt); f, color_of, res = allocate(ex); assert not check(ex, f, color_of)
rng = np.random.default_rng(0); A = rng.standard_normal((64, 64)).astype(np.float32); B = rng.standard_normal((64, 64)).astype(np.float32)
C = execute_physical(ex, f, color_of, A, B)
out = emit_csl.emit(ex, f, color_of, f"{ROOT}/out_meshgemm_8x8", arch=ARCH)
tiles = initial_tiles(ex, A, B)
json.dump({f"{y},{x}": {"A": tA.ravel().tolist(), "B": tB.ravel().tolist()} for (y, x), (tA, tB) in tiles.items()}, open(f"{out}/initial_tiles.json", "w"))
np.save(f"{out}/reference_C.npy", A @ B)
json.dump({f"{pe[0]},{pe[1]}": {"ring_row": p.ring_row, "ring_col": p.ring_col} for pe, p in ex.programs.items()}, open(f"{out}/pe_programs.json", "w"))
np.save(f"{out}/A.npy", A); np.save(f"{out}/B.npy", B); json.dump({"place_row": S4.interleave(8), "place_col": S4.interleave(8)}, open(f"{out}/skew.json", "w"))
r = S4.analytic_circulation_cost(8, 8, 8, 1, 1, 1, 1, "interleave", "interleave", 64, 64, 64, S4.HW(gamma=1.5))
json.dump({"predicted_cycles": r["cost"], "predicted_cycles_serial": r["comm"] + r["compute"] + 0.0, "comm": r["comm"], "compute": r["compute"], "gamma": 1.5,
           "note": "predicted_cycles assumes comm/compute overlap (max); the wse3 sim showed ~0.6% overlap, compare with predicted_cycles_serial = comm + compute"}, open(f"{out}/model.json", "w"))
print(f"meshgemm: colors={res['colors']}  physical end-to-end vs A@B: {np.abs(C - A @ B).max():.2e}")

# ---------------- MeshGEMM f16 (equal-precision comparison with WaferLLM)
pt16 = IRPoint("circulation", 8, 8, {"m": 64, "k": 64, "n": 64, "placement": "interleave"}, dtype="f16")
ex16 = expand(pt16); f16f, color_of16, _ = allocate(ex16)
out16 = emit_csl.emit(ex16, f16f, color_of16, f"{ROOT}/out_meshgemm_8x8_f16", arch=ARCH, dtype="f16")
tiles16 = initial_tiles(ex16, A, B)
json.dump({f"{y},{x}": {"A": tA.ravel().tolist(), "B": tB.ravel().tolist()} for (y, x), (tA, tB) in tiles16.items()}, open(f"{out16}/initial_tiles.json", "w"))
np.save(f"{out16}/reference_C.npy", A @ B)
json.dump({f"{pe[0]},{pe[1]}": {"ring_row": p.ring_row, "ring_col": p.ring_col} for pe, p in ex16.programs.items()}, open(f"{out16}/pe_programs.json", "w"))
np.save(f"{out16}/A.npy", A); np.save(f"{out16}/B.npy", B); json.dump({"place_row": S4.interleave(8), "place_col": S4.interleave(8)}, open(f"{out16}/skew.json", "w"))
json.dump({"note": "f16 variant; WaferLLM MeshGEMM measured 5,901 cycles (f16, 8x8, 64^3, SDK 1.4.0 sim); our f16 sim run 5,276"}, open(f"{out16}/model.json", "w"))

# ---------------- dataflow TRSM / Cholesky
DF.LITE = False
for kind, S, outname, title in (("trsm", DF.trsm_2d(8, 8, 64, 64, 8), "out_trsm_8x8", "dataflow 2D block-cyclic TRSM, 8x8, n=r=64, b=8"),
                                ("chol", DF.chol_2d(8, 8, 64, 8), "out_chol_8x8", "dataflow 2D block-cyclic Cholesky, 8x8, n=64, b=8")):
    assert S.verify()[0]
    exdf = expand_df.expand_dataflow(S)
    ok, res, color_of = expand_df.validate(exdf, verbose=True)
    assert ok
    f = F.Fabric(8, 8); f.allocate([exdf.streams], auto_split=False)
    emit_interp.STORE_MAPS = {}
    tables, stores, qmaps = emit_interp.program_df(exdf, color_of, 8)
    outdir = f"{ROOT}/{outname}"
    info = emit_interp.emit(8, 8, f, tables, stores, qmaps, outdir, title, arch=ARCH)
    MIS.make(kind, 8, 8, 64, 8, outdir)
    init = {k: np.array(v, np.float32) for k, v in json.load(open(f"{outdir}/initial_store.json")).items()}
    store = interp_numpy.run(outdir, 8, 8, f, init)
    expect = json.load(open(f"{outdir}/expected_store.json"))
    err = max(float(np.abs(store[tuple(map(int, k.split(",")))][off:off + len(vals)] - np.array(vals, np.float32)).max()) for k, blocks in expect.items() for name, (off, vals) in blocks.items())
    print(f"{kind}: colors={info['colors']} prog={info['maxlen']} store={info['maxstore']}  numpy-interpreter end-to-end vs LAPACK: {err:.2e}")

# ---------------- dataflow TRSM / Cholesky, per-source MULTICAST lowering (h+w colors, runtime rebinding)
for kind, S, outname, title in (("trsm", DF.trsm_2d(8, 8, 64, 64, 8), "out_trsm_8x8_multicast", "dataflow TRSM 8x8 n=r=64 b=8, per-source multicast + input-queue rebinding"),
                                ("chol", DF.chol_2d(8, 8, 64, 8), "out_chol_8x8_multicast", "dataflow Cholesky 8x8 n=64 b=8, per-source multicast + input-queue rebinding")):
    exdf = expand_df.expand_dataflow_multicast(S)
    ok, res, color_of = expand_df.validate_multicast(exdf, verbose=True); assert ok
    f = F.Fabric(8, 8); f.allocate([exdf.streams], auto_split=False)
    emit_interp.STORE_MAPS = {}
    tables, stores, qmaps = emit_interp.program_df(exdf, color_of, 8)
    outdir = f"{ROOT}/{outname}"
    info = emit_interp.emit(8, 8, f, tables, stores, qmaps, outdir, title, arch=ARCH)
    MIS.make(kind, 8, 8, 64, 8, outdir)
    mj = json.load(open(f"{outdir}/model.json")); mj["predicted_cycles"], mj["relay_model_cycles"] = mj["flood_model_cycles"], mj["predicted_cycles"]
    mj["note"] = "predicted_cycles uses the hardware-flooding model (per-source multicast); relay_model_cycles is the store-and-forward alternative"
    json.dump(mj, open(f"{outdir}/model.json", "w"))
    init = {k: np.array(v, np.float32) for k, v in json.load(open(f"{outdir}/initial_store.json")).items()}
    store = interp_numpy.run(outdir, 8, 8, f, init)
    expect = json.load(open(f"{outdir}/expected_store.json"))
    err = max(float(np.abs(store[tuple(map(int, k.split(",")))][off:off + len(vals)] - np.array(vals, np.float32)).max()) for k, blocks in expect.items() for name, (off, vals) in blocks.items())
    nreb = sum(1 for t in tables.values() for row in t if row[0] == 13)
    print(f"{kind} (multicast): colors={info['colors']} prog={info['maxlen']} rebinds={nreb}  numpy-interpreter end-to-end vs LAPACK: {err:.2e}")

# ---------------- 3D
pt = IRPoint("3d", 8, 8, {"c_r": 2, "c_c": 2, "layout": "interleaved", "m": 64, "k": 64, "n": 64, "inlayer": "local"})
ex3 = expand_3d_local(pt); comm = [p for p in ex3.phases if p.streams]
f3 = F.Fabric(8, 8); res3 = f3.allocate([ph.bundles for ph in comm], auto_split=False); assert res3["ok"]
color_of3 = {nm: c.cid for c in f3.colors for names in c.names for nm in names}
emit_interp.STORE_MAPS = {}
tables, stores, qmaps = emit_interp.program_3d(ex3, color_of3)
outdir = f"{ROOT}/out_3d_c4_interleaved"
info = emit_interp.emit(8, 8, f3, tables, stores, qmaps, outdir, "3D local layers c=2x2 interleaved, 8x8, 64^3", arch=ARCH)
import make_initial_store_3d as M3
M3.make(8, 8, 2, 2, "interleaved", 64, 64, 64, outdir)
init = {k: np.array(v, np.float32) for k, v in json.load(open(f"{outdir}/initial_store.json")).items()}
store = interp_numpy.run(outdir, 8, 8, f3, init)
expect = json.load(open(f"{outdir}/expected_store.json"))
err = max(float(np.abs(store[tuple(map(int, k.split(",")))][off:off + len(vals)] - np.array(vals, np.float32)).max()) for k, blocks in expect.items() for name, (off, vals) in blocks.items())
print(f"3d: colors={info['colors']} prog={info['maxlen']} store={info['maxstore']}  numpy-interpreter end-to-end vs A@B: {err:.2e}")
