import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Class-B template: iterated Jacobi 5-point stencil with halo exchange, through the generic path
   dataflow.stencil_2d (repeat body) -> expand_dataflow_segments -> emit_df_unrolled (lean carrier with a loop)
and the static transpose (class D) through the same path with L-shaped routes.  Both numpy-checked."""
import sys, os, json; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, dataflow as DF, expand_df, emit_interp, emit_df_unrolled, interp_numpy, localgen
DF.LITE = False


def _emit(S, dtype, arch, out, title, **kw):
    F.ARCH = "wse3-sim-1.4"; F.POSITIONS_PER_COLOR = 1
    ok, why = S.verify(); assert ok, why
    ex = expand_df.expand_dataflow_segments(S); ok, res, color_of = expand_df.validate(ex, verbose=False); assert ok, res
    qok, qinfo = expand_df.segment_queue_check(ex, color_of); assert qok, qinfo
    f = F.Fabric(S.h, S.w); f.allocate([ex.streams], auto_split=False)
    emit_interp.STORE_MAPS = {}; tables, stores, qmaps = emit_interp.program_df(ex, color_of, S.b)
    os.makedirs(out, exist_ok=True)
    info = emit_df_unrolled.emit(S.h, S.w, f, tables, stores, qmaps, out, title, arch=arch, dtype=dtype, **kw)
    if arch == "wse3-hw": open(f"{out}/HW_DIALECT", "w").write("")
    return f, info, res, qinfo


def jacobi_ref(u, T, diag=False):
    for _ in range(T):
        P = np.zeros((u.shape[0] + 2, u.shape[1] + 2), np.float32); P[1:-1, 1:-1] = u
        if diag: u = 0.125 * (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:] + P[:-2, :-2] + P[:-2, 2:] + P[2:, :-2] + P[2:, 2:])
        else: u = 0.25 * (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:])
    return u


def build_stencil(h, w, Ny, Nx, T, dtype, arch, out, diag=False, tiles=False):
    """tiles: the 5-point update is tilegen's k_stencil5 with the four halo strips as fabric STREAMS (read by the
    kernel straight from the input queues, never landed); the hand-written `halo` strip extraction stays."""
    S = DF.stencil_2d(h, w, Ny, Nx, T, diag=diag); bx, by = S.stencil
    kw = {}
    if tiles:
        assert not diag, "the streamed tile kernel exists for the 5-point stencil only"
        import blockdag as BD; BD.tiles_for(S, ["stencil"]); kw["tiles"] = list(S.tiles.values()); interp_numpy.TILES = kw["tiles"]
    f, info, res, qinfo = _emit(S, dtype, arch, out, f"Jacobi{9 if diag else 5} {Ny}x{Nx} on {h}x{w} T={T} {dtype} LEAN loop" + (" tilegen-streamed" if tiles else ""), stencil_dims=(bx, by), **kw)
    rng = np.random.default_rng(0); u0 = rng.standard_normal((Ny, Nx)).astype(np.float32); uT = jacobi_ref(u0, T, diag)
    init, expect = {}, {}
    for pe, smap in emit_interp.STORE_MAPS.items():
        key = f"{pe[0]},{pe[1]}"; arr = np.zeros(info["maxstore"], np.float32)
        for name, (off, ln) in smap.items():
            parts = name.split("_")
            if parts[0] == "u":
                py, px = int(parts[1]), int(parts[2])
                arr[off:off + ln] = u0[py * bx:(py + 1) * bx, px * by:(px + 1) * by].ravel()
                expect.setdefault(key, {})[name] = [off, uT[py * bx:(py + 1) * bx, px * by:(px + 1) * by].ravel().tolist()]
        init[key] = arr.tolist()
    json.dump(init, open(f"{out}/initial_store.json", "w")); json.dump(expect, open(f"{out}/expected_store.json", "w"))
    json.dump({"schedule": S.name, "colors": res["colors"], "queues": qinfo, "tile": [bx, by], "T": T, "classes": info["classes"],
               "kernel": "tilegen k_stencil5, halos streamed" if tiles else "hand-written localgen stencil",
               "model_steady_cycles_per_iter_uncalibrated": None}, open(f"{out}/model.json", "w"), indent=1)
    interp_numpy.STENCIL_DIMS = (bx, by)
    store = interp_numpy.run(out, h, w, f, {k: np.array(v, np.float32) for k, v in init.items()})
    err = max(float(np.abs(store[tuple(map(int, k.split(",")))][off:off + len(v)] - np.array(v, np.float32)).max()) for k, bl in expect.items() for n_, (off, v) in bl.items())
    print(f"{out}: colors={res['colors']} queues={qinfo} classes={info['classes']} prog={info['maxlen']}  numpy executor vs reference after T={T}: {err:.2e}")
    return err


def jacobi6_ref(u, T):
    """3D 6-neighbour Jacobi, zero Dirichlet on all faces (wse-stencil loop-kernel): u (h, w, Z)"""
    for _ in range(T):
        P = np.zeros((u.shape[0] + 2, u.shape[1] + 2, u.shape[2] + 2), np.float32); P[1:-1, 1:-1, 1:-1] = u
        u = (P[:-2, 1:-1, 1:-1] + P[2:, 1:-1, 1:-1] + P[1:-1, :-2, 1:-1] + P[1:-1, 2:, 1:-1] + P[1:-1, 1:-1, :-2] + P[1:-1, 1:-1, 2:]) * np.float32(1.0 / 6.0)
    return u


def build_stencil_col(h, w, Z, T, dtype, arch, out):
    """column-per-PE mapping (dataflow.stencil_col + tilegen k_stencil_col, the four neighbour columns streamed):
    the same mapping as csl-examples 25-pt-stencil and EPCC wse-stencil, so the two can be compared on one grid.
    T even.  Package layout identical to build_stencil (initial_store / expected_store / model.json, run.py)."""
    S = DF.stencil_col(h, w, Z, T)
    import blockdag as BD; BD.tiles_for(S, ["stencil_col"]); kw = {"tiles": list(S.tiles.values())}; interp_numpy.TILES = kw["tiles"]
    f, info, res, qinfo = _emit(S, dtype, arch, out, f"Jacobi6 column-per-PE {h}x{w}x{Z} T={T} {dtype} LEAN loop tilegen-streamed", **kw)
    rng = np.random.default_rng(0); u0 = rng.standard_normal((h, w, Z)).astype(np.float32); uT = jacobi6_ref(u0, T)
    init, expect = {}, {}
    for pe, smap in emit_interp.STORE_MAPS.items():
        key = f"{pe[0]},{pe[1]}"; arr = np.zeros(info["maxstore"], np.float32)
        for name, (off, ln) in smap.items():
            parts = name.split("_")
            if parts[0] == "u":
                py, px = int(parts[1]), int(parts[2])
                if 0 <= py < h and 0 <= px < w and (py, px) == pe:          # owned column (ghosts stay zero; landed copies are filled by the exchange)
                    arr[off:off + ln] = u0[py, px]
                    expect.setdefault(key, {})[name] = [off, uT[py, px].tolist()]
        init[key] = arr.tolist()
    json.dump(init, open(f"{out}/initial_store.json", "w")); json.dump(expect, open(f"{out}/expected_store.json", "w"))
    json.dump({"schedule": S.name, "colors": res["colors"], "queues": qinfo, "Z": Z, "T": T, "classes": info["classes"], "mapping": "column-per-PE",
               "kernel": "tilegen k_stencil_col, neighbour columns streamed", "tile_cycles": {k: S.tile_cost[k] for k in S.tiles}}, open(f"{out}/model.json", "w"), indent=1)
    store = interp_numpy.run(out, h, w, f, {k: np.array(v, np.float32) for k, v in init.items()})
    err = max(float(np.abs(store[tuple(map(int, k.split(",")))][off:off + len(v)] - np.array(v, np.float32)).max()) for k, bl in expect.items() for n_, (off, v) in bl.items())
    print(f"{out}: colors={res['colors']} queues={qinfo} classes={info['classes']} prog={info['maxlen']}  numpy executor vs reference after T={T}: {err:.2e}")
    return err


def build_transpose(n, b, dtype, arch, out):
    S = DF.transpose_2d(n, n, b)
    f, info, res, qinfo = _emit(S, dtype, arch, out, f"transpose {n}x{n} b={b} {dtype} LEAN L-routes", transpose_b=b)
    rng = np.random.default_rng(1); A = rng.standard_normal((n * b, n * b)).astype(np.float32); At = A.T
    init, expect = {}, {}
    for pe, smap in emit_interp.STORE_MAPS.items():
        key = f"{pe[0]},{pe[1]}"; arr = np.zeros(info["maxstore"], np.float32)
        for name, (off, ln) in smap.items():
            parts = name.split("_"); i, j = int(parts[1]), int(parts[2])
            if parts[0] == "A" and pe == (i, j): arr[off:off + ln] = A[i * b:(i + 1) * b, j * b:(j + 1) * b].ravel()
            if parts[0] == "At" and pe == (i, j): expect.setdefault(key, {})[name] = [off, At[i * b:(i + 1) * b, j * b:(j + 1) * b].ravel().tolist()]
        init[key] = arr.tolist()
    json.dump(init, open(f"{out}/initial_store.json", "w")); json.dump(expect, open(f"{out}/expected_store.json", "w"))
    json.dump({"schedule": S.name, "colors": res["colors"], "queues": qinfo, "classes": info["classes"]}, open(f"{out}/model.json", "w"), indent=1)
    interp_numpy.TRANSPOSE_B = b
    store = interp_numpy.run(out, n, n, f, {k: np.array(v, np.float32) for k, v in init.items()})
    err = max(float(np.abs(store[tuple(map(int, k.split(",")))][off:off + len(v)] - np.array(v, np.float32)).max()) for k, bl in expect.items() for n_, (off, v) in bl.items())
    print(f"{out}: colors={res['colors']} queues={qinfo} classes={info['classes']} prog={info['maxlen']}  numpy executor vs A^T: {err:.2e}")
    return err


if __name__ == "__main__":
    for arch, d in (("wse3-sim-1.4", "sim"), ("wse3-hw", "hw")):
        for dtype in ("f32",):
            build_stencil(8, 8, 64, 64, 10, dtype, arch, f"{_ROOT}/experiments/stencil/{d}/jacobi5_8x8_64_T10_{dtype}")
            build_stencil(4, 4, 32, 32, 3, dtype, arch, f"{_ROOT}/experiments/stencil/{d}/jacobi5_4x4_32_T3_{dtype}")
            build_stencil(8, 8, 64, 64, 10, dtype, arch, f"{_ROOT}/experiments/stencil/{d}/jacobi9_8x8_64_T10_{dtype}", diag=True)
            build_stencil(4, 4, 24, 36, 3, dtype, arch, f"{_ROOT}/experiments/stencil/{d}/jacobi9_4x4_24x36_T3_{dtype}", diag=True)
            build_transpose(8, 8, dtype, arch, f"{_ROOT}/experiments/transpose/{d}/transpose_8x8_b8_{dtype}")
