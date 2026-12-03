"""
autogen.py -- the one call a user makes (2026-11-24; rectangular tiles).

    autogen.compile(equations, sizes, axes, h, w, tiles, data, out, arch)

sizes     {"m": 64, "k": 32, "n": 96}                 the problem's axes and their lengths (compile-time constants)
axes      {"A": ("m","k"), "B": ("k","n"), "C": ("m","n")}   which axis each matrix's rows / columns run along;
                                                       an axis may appear twice (a square symmetric C: ("m","m"))
equations(counts, tile) -> BlockDAG                   the algorithm; counts = {axis: number of tiles}, tile = {axis: tile
                                                       length}.  Block ("A", i, j) is tile row i, tile column j of A.
tiles     ["gemm_nt", ...]                            names of the tile kernels used (tilegen.LIBRARY or user-registered)
data(sizes, tile) -> (inputs, expected)               numpy matrices by name, with the shapes implied by `axes`

The compiler searches one tile length per AXIS (so tiles are rectangles bm x bk, bk x bn, ...) and the placement,
prices every candidate (tile kernels by tilegen, communication by the DAG model), emits the best through the lean
pipeline, fills the stores from data(), and runs the instruction-level check.
"""
from __future__ import annotations
import os, sys, json, itertools
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "compiler"))
import numpy as np
import dataflow as DF, blockdag as BD, tilegen as TG, fabric as F
import expand_df, emit_interp, emit_df_unrolled, check_package, cost_dag as CD
DF.LITE = False

LEAN = dict(HOP=10, LINK_W=1, TASK=30, relay=False, HOP_PT=5, contention=True)     # lean-carrier constants (CS-3 GEMV fit)


def _shapes(axes, tile): return {M: (tile[a0], tile[a1]) for M, (a0, a1) in axes.items()}


def candidates(equations, sizes, axes, h, w, tiles, tile_sizes=(4, 8, 16, 32), placements=("cyclic", "blocked")):
    rows = []
    ax = list(sizes)
    for choice in itertools.product(*[[t for t in tile_sizes if sizes[a] % t == 0] for a in ax]):
        tile = dict(zip(ax, choice)); counts = {a: sizes[a] // tile[a] for a in ax}
        g = equations(counts, tile); shapes = _shapes(axes, tile)
        for pname in placements:
            nbmax = max(counts.values())
            place = DF.cyclic_home(h, w) if pname == "cyclic" else DF.blocked_home(h, w, nbmax)
            try: S = BD.schedule(g, h, w, place, name=f"{g.name} {pname} " + " ".join(f"{a}={sizes[a]}/{tile[a]}" for a in ax), shapes=shapes)
            except ValueError: continue                      # e.g. blocked placement with a tile count the grid cannot hold
            ok, why = S.verify()
            if not ok: continue
            BD.tiles_for(S, tiles)
            mem = max(sum(S.words_of(bk) for bk in S.initial if S.home(bk) == pe) for pe in {S.home(bk) for bk in S.initial})
            rows.append(dict(tile=tile, counts=counts, shapes=shapes, placement=pname, S=S, g=g, cost=CD.simulate(S, **LEAN), mem=mem, steps=len(S.steps), comm=BD.comm_volume(S)))
    rows.sort(key=lambda r: r["cost"]); return rows


def emit(S, shapes, h, w, out, arch, data, sizes, tile):
    F.ARCH = "wse3-sim-1.4"; F.POSITIONS_PER_COLOR = 1
    ex = expand_df.expand_dataflow(S); ok, res, color_of = expand_df.validate(ex, verbose=False); assert ok, res
    f = F.Fabric(h, w); f.allocate([ex.streams], auto_split=False)
    emit_interp.STORE_MAPS = {}; tables, stores, qmaps = emit_interp.program_df(ex, color_of, 1)
    os.makedirs(out, exist_ok=True)
    tl = list(getattr(S, "tiles", {}).values()) or None
    info = emit_df_unrolled.emit(h, w, f, tables, stores, qmaps, out, f"{S.name} LEAN", arch=arch, tiles=tl)
    if arch == "wse3-hw": open(f"{out}/HW_DIALECT", "w").write("")
    inputs, expected = data(sizes, tile)
    init, expect = {}, {}
    for pe, smap in emit_interp.STORE_MAPS.items():
        key = f"{pe[0]},{pe[1]}"; arr = np.zeros(max((off + ln for off, ln in smap.values()), default=0), np.float32)
        for name, (off, ln) in smap.items():
            parts = name.split("_")
            if parts[0].startswith("_") or len(parts) < 3: continue
            kind, i, j = parts[0], int(parts[1]), int(parts[2])
            if S.home((kind, i, j)) != pe: continue
            r, c = shapes[kind]; sl = (slice(i * r, (i + 1) * r), slice(j * c, (j + 1) * c))
            if kind in inputs: arr[off:off + ln] = inputs[kind][sl].ravel()
            if kind in expected and expected[kind] is not None:
                expect.setdefault(key, {})[name] = [off, expected[kind][sl].ravel().tolist()]
        init[key] = arr.tolist()
    json.dump(init, open(f"{out}/initial_store.json", "w")); json.dump(expect, open(f"{out}/expected_store.json", "w"))
    return info


def compile(equations, sizes, axes, h, w, tiles, data, out, arch="wse3-hw", tile_sizes=(4, 8, 16, 32), placements=("cyclic", "blocked"), verbose=True, show=12):
    rows = candidates(equations, sizes, axes, h, w, tiles, tile_sizes, placements)
    if verbose:
        print(f"search over tile sizes per axis x placement ({len(rows)} candidates, DAG model with lean-carrier constants):")
        for r in rows[:show]:
            tl = " ".join(f"{a}:{r['tile'][a]}" for a in sizes)
            print(f"  tiles {tl:18s} {r['placement']:8s} steps {r['steps']:4d} multicasts {r['comm'][0]:5d} dest-words {r['comm'][1]:7d} mem/PE {r['mem']:6d}  cycles {r['cost']:9.0f}")
        if len(rows) > show: print(f"  ... {len(rows) - show} more")
    best = rows[0]
    info = emit(best["S"], best["shapes"], h, w, out, arch, data, sizes, best["tile"])
    err = check_package.check(out, h, w)
    if verbose: print(f"chosen tiles {best['tile']} {best['placement']}: {info['classes']} PE classes, {info['colors']} colors; package {out}")
    return best, out, err
