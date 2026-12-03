import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Three-column GEMM experiment package (column 2 and 3 are OUR generator; column 1 is WaferLLM's own code).
Configurations aligned with WaferLLM: inputs resident (memcpy untimed), f16 (f32 also for our own comparison),
WaferLLM's benchmark size 256x256 PEs / 4096^3, plus 8x8 / 64^3 and 128^3.  Correctness: same seeded inputs,
max relative error on |ref|>1 (f16 <= 2e-2, f32 <= 1e-4)."""
import sys, os, json; sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
import numpy as np, fabric as F, schedule_v4 as S4
from ir_point import IRPoint; from expand import expand; from route import allocate; import emit_csl
F.POSITIONS_PER_COLOR = 1
ROOT = "/mnt/user-data/outputs/gemm_3col"
CONFIGS = [(8, 64), (8, 128)]
for (P, n) in CONFIGS:
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n)).astype(np.float32); B = rng.standard_normal((n, n)).astype(np.float32)
    for dtype in ("f16", "f32"):
        for arch, tree in (("wse3-sim-1.4", "sim"), ("wse3-hw", "hw")):
            pt = IRPoint("circulation", P, P, {"m": n, "k": n, "n": n, "placement": "interleave"}, dtype=dtype)
            ex = expand(pt); f, color_of, res = allocate(ex)
            out = f"{ROOT}/{tree}/col2_meshgemm_{P}x{P}_{n}_{dtype}"
            emit_csl.emit(ex, f, color_of, out, arch=arch, dtype=dtype)
            np.save(f"{out}/A.npy", A); np.save(f"{out}/B.npy", B)
            place = S4.interleave(P)
            json.dump({"place_row": place, "place_col": place}, open(f"{out}/skew.json", "w"))
            hw = S4.HW(tile_gamma=True, step_overhead=700)
            r = S4.analytic_circulation_cost(P, P, P, 1, 1, 1, 1, "interleave", "interleave", n, n, n, hw)
            json.dump({"predicted_cycles": r["cost"], "note": "calibrated model (f32 constants)"}, open(f"{out}/model.json", "w"))
            if arch == "wse3-hw": open(f"{out}/HW_DIALECT", "w").write("")
            print(f"{out}: colors={res['colors']} tile {ex.tile}")
