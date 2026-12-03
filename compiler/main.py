import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.normpath(_os.path.join(_HERE, ".."))
"""Milestone 1 driver: IR point (8x8 MeshGEMM) -> per-PE programs -> fabric routes -> CSL + host
script, with the numpy reference, the initial tile layout for the host, and the model's cycle
prediction, plus the program/route consistency check."""
import sys, os, json
sys.path.insert(0, _ROOT)
import numpy as np
from ir_point import IRPoint
from expand import expand
from route import allocate, check
from reference import run_reference, initial_tiles
from emit_csl import emit
import schedule_v4 as S4

pt = IRPoint("circulation", 8, 8, {"m": 64, "k": 64, "n": 64, "placement": "interleave"})
ex = expand(pt)
f, color_of, res = allocate(ex)
problems = check(ex, f, color_of)
print(f"IR point: {pt.family} {pt.h}x{pt.w} m={pt.params['m']} k={pt.params['k']} n={pt.params['n']} placement={pt.params['placement']}")
print(f"expanded: {len(ex.programs)} PE programs, {ex.steps} steps, tile {ex.tile}, streams {[n for n, _ in ex.streams]}")
print(f"fabric: {res['colors']} colors, {res['positions']} positions; stream->color {color_of}")
print(f"program/route consistency: {'OK' if not problems else problems[:5]}")
# numerical reference
rng = np.random.default_rng(0)
A = rng.standard_normal((64, 64)).astype(np.float32); B = rng.standard_normal((64, 64)).astype(np.float32)
C = run_reference(ex, A, B)
err = np.abs(C - A @ B).max()
print(f"schedule semantics (numpy execution of the per-PE programs) vs A@B: max abs error {err:.2e}")
# model prediction
hw = S4.HW(gamma=1.5)
r = S4.analytic_circulation_cost(8, 8, 8, 1, 1, 1, 1, "interleave", "interleave", 64, 64, 64, hw)
print(f"model: predicted makespan {r['cost']:.0f} cycles (comm {r['comm']:.0f}, compute {r['compute']:.0f})")
# emit
out = emit(ex, f, color_of, _HERE + "/out_meshgemm_8x8")
tiles = initial_tiles(ex, A, B)
json.dump({f"{y},{x}": {"A": tA.ravel().tolist(), "B": tB.ravel().tolist()} for (y, x), (tA, tB) in tiles.items()},
          open(os.path.join(out, "initial_tiles.json"), "w"))
np.save(os.path.join(out, "reference_C.npy"), A @ B)
json.dump({"predicted_cycles": r["cost"], "comm": r["comm"], "compute": r["compute"], "gamma": 1.5}, open(os.path.join(out, "model.json"), "w"))
json.dump({f"{pe[0]},{pe[1]}": {"ring_row": p.ring_row, "ring_col": p.ring_col, "buffers": p.buffers,
           "step0": {"sends": p.steps[0].sends, "recvs": p.steps[0].recvs}} for pe, p in ex.programs.items()},
          open(os.path.join(out, "pe_programs.json"), "w"), indent=1)
print("emitted:", sorted(os.listdir(out)))
