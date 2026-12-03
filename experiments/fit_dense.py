"""Dense carrier constants refit on the CS-3 points (2026-12-01, after batch4 G3 measured the tile slowdown and the idle share).

Grid search over (HOP, LINK_W, TASK, TILE_SCALE) of cost_dag.simulate on the dense packages with a silicon number,
minimising the rms log error.  The batch4 prof packages said idle (waiting) is ~70% of a PE's time and protocol ~13%,
and the tile1 packages said the tile kernels run 2.3-2.6x slower than tilegen.cost; this fit lets the model's waiting
(HOP, LINK_W) and tile terms both move and reports the per-PE buckets of the fit so the two measured shares can be
checked against it.  Writes experiments/fit_dense.json; cost_dag.SILICON takes the result by hand.

Usage: python experiments/fit_dense.py
"""
import sys, os, json, math, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "compiler"))
import numpy as np, dataflow as DF, blockdag as BD, cost_dag as CD, layering as LY
from model_breakdown import sched, CASES

def trsm_sched(n, b=8):
    DF.LITE = False; nb = n // b; g = BD.trsm_dag(nb, nb, b); place = DF.placement("cyclic", 8, 8, nb)
    S = BD.schedule(g, 8, 8, place, b); BD.tiles_for(S, ["trsm", "gemm_sub"], b); return S

POINTS = [(label, mk, sil) for label, mk, sil, pkg, src in CASES] + [("trsm n=64 seg (batch4b)", lambda: trsm_sched(64), 40184)]
PROF = {64: (7542, 5647, 30080), 128: (40718, 13216, 139741)}      # batch4 G3 role_chol prof: ops / protocol / idle, per-PE mean

def main():
    import tilegen; tilegen.TILE_COST = "lean"     # this fit is the factor-on-lean form; the measured form is fit_tile.py
    scheds = [(label, mk(), sil) for label, mk, sil in POINTS]
    best = None
    for HOP, LW, TASK, TS in itertools.product((5, 10, 20, 30, 45, 60), (0.5, 1, 1.5, 2, 3), (10, 20, 30, 45, 60), (1.0, 1.5, 2.0, 2.3, 2.6, 3.0)):
        CD.TILE_SCALE = TS
        errs = []
        for label, S, sil in scheds:
            m = CD.simulate(S, HOP=HOP, LINK_W=LW, TASK=TASK, relay=False, HOP_PT=5, contention=True)
            errs.append(math.log(m / sil))
        rms = float(np.sqrt(np.mean(np.square(errs))))
        if best is None or rms < best[0]: best = (rms, HOP, LW, TASK, TS)
    rms, HOP, LW, TASK, TS = best
    print(f"fit on {len(scheds)} CS-3 dense points: HOP={HOP} LINK_W={LW} TASK={TASK} TILE_SCALE={TS}  rms log err {rms:.3f}")
    CD.TILE_SCALE = TS; out = {"HOP": HOP, "LINK_W": LW, "TASK": TASK, "TILE_SCALE": TS, "rms_log": rms, "points": []}
    for label, S, sil in scheds:
        st = {}; m = CD.simulate(S, HOP=HOP, LINK_W=LW, TASK=TASK, relay=False, HOP_PT=5, contention=True, stats=st)
        b = st[st["last_pe"]]; tot = max(1, b["work"] + b["task"] + b["posts"] + b["idle"] + b["seg"])
        print(f"  {label:26s} silicon {sil:8d}  model {m:8.0f}  x{m / sil:.2f}   last PE: work {b['work'] / tot:.0%} protocol {(b['task'] + b['posts'] + b['seg']) / tot:.0%} idle {b['idle'] / tot:.0%}")
        out["points"].append({"label": label, "silicon": sil, "model": round(m), "work": round(b["work"]), "protocol": round(b["task"] + b["posts"] + b["seg"]), "idle": round(b["idle"])})
    for n, (ops, prot, idle) in PROF.items():
        t = ops + prot + idle; print(f"  measured role_chol n={n} prof: ops {ops / t:.0%} protocol {prot / t:.0%} idle {idle / t:.0%}")
    CD.TILE_SCALE = 1.0
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "fit_dense.json"), "w"), indent=1)

if __name__ == "__main__": main()
